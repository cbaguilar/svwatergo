package api

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"

	"github.com/cbaguilar/svwatergo/internal/systemservice"
	"github.com/gin-gonic/gin"
)

const (
	maxUploadJSONBytes     = 16 << 20
	maxUploadZipBytes      = 64 << 20
	maxUploadZipEntryBytes = 32 << 20
	maxUploadRecords       = 100000
)

func isRequestTooLarge(err error) bool {
	var maxErr *http.MaxBytesError
	return errors.As(err, &maxErr)
}

func parseUploadErrorStatus(err error) (int, gin.H) {
	if isRequestTooLarge(err) {
		return http.StatusRequestEntityTooLarge, gin.H{"error": "upload body is too large"}
	}
	return http.StatusBadRequest, gin.H{"error": err.Error()}
}

//gin handler, SaveSensorDataHandler

// SaveSensorDataHandler is a gin handler that saves sensor data to the database.
// It needs to take in the body bytes, and pass it to the ingestion service.

func SaveSensorDataHandler(ingestion *systemservice.DataIngestionService) gin.HandlerFunc {
	return func(c *gin.Context) {
		records, err := parseUploadRecords(c)
		if err != nil {
			status, payload := parseUploadErrorStatus(err)
			c.JSON(status, payload)
			return
		}

		type recResult struct {
			Index  int         `json:"index"`
			Status string      `json:"status"`
			Error  string      `json:"error,omitempty"`
			Detail interface{} `json:"detail,omitempty"`
		}
		results := make([]recResult, 0, len(records))

		for i, rec := range records {
			raw, err := json.Marshal(rec)
			if err != nil {
				results = append(results, recResult{
					Index:  i,
					Status: "failed",
					Error:  "marshal record",
				})
				continue
			}
			if err := ingestion.Consume(raw); err != nil {
				results = append(results, recResult{
					Index:  i,
					Status: "failed",
					Error:  err.Error(),
				})
				continue
			}
			results = append(results, recResult{
				Index:  i,
				Status: "ok",
			})
		}

		code := http.StatusOK
		for _, r := range results {
			if r.Status != "ok" {
				code = http.StatusMultiStatus /* 207 */
				break
			}
		}
		c.JSON(code, gin.H{"results": results, "dry_run": ingestion.DryRun})
	}
}

// SaveSensorDataCaptureOnlyHandler accepts and parses ingestion payloads but does not
// persist them. This is useful for shadow traffic in read-only mode.
func SaveSensorDataCaptureOnlyHandler() gin.HandlerFunc {
	return func(c *gin.Context) {
		records, err := parseUploadRecords(c)
		if err != nil {
			status, payload := parseUploadErrorStatus(err)
			c.JSON(status, payload)
			return
		}

		type recResult struct {
			Index  int    `json:"index"`
			Status string `json:"status"`
		}
		results := make([]recResult, 0, len(records))
		for i := range records {
			results = append(results, recResult{
				Index:  i,
				Status: "captured",
			})
		}
		c.JSON(http.StatusOK, gin.H{
			"results":    results,
			"read_only":  true,
			"db_written": false,
		})
	}
}

func parseUploadRecords(c *gin.Context) ([]map[string]any, error) {
	ct := c.GetHeader("Content-Type")
	if strings.Contains(strings.ToLower(ct), "application/zip") {
		limited := http.MaxBytesReader(c.Writer, c.Request.Body, maxUploadZipBytes)
		return parseZipRecords(limited)
	}

	limited := http.MaxBytesReader(c.Writer, c.Request.Body, maxUploadJSONBytes)
	body, err := io.ReadAll(limited)
	if err != nil {
		if isRequestTooLarge(err) {
			return nil, err
		}
		return nil, errors.New("failed to read body")
	}
	return parseJSONRecords(body)
}

func parseJSONRecords(body []byte) ([]map[string]any, error) {
	var records []map[string]any
	if err := json.Unmarshal(body, &records); err == nil {
		if len(records) > maxUploadRecords {
			return nil, errors.New("too many records in upload")
		}
		return records, nil
	}
	var single map[string]any
	if err := json.Unmarshal(body, &single); err == nil {
		return []map[string]any{single}, nil
	}
	return nil, errors.New("invalid JSON")
}

func parseZipRecords(r io.Reader) ([]map[string]any, error) {
	raw, err := io.ReadAll(r)
	if err != nil {
		return nil, errors.New("failed to read zip body")
	}
	zr, err := zip.NewReader(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		return nil, errors.New("invalid zip")
	}
	for _, f := range zr.File {
		name := strings.ToLower(f.Name)
		if name == "temp.txt" || strings.HasSuffix(name, "/temp.txt") {
			if f.UncompressedSize64 > maxUploadZipEntryBytes {
				return nil, errors.New("temp.txt is too large")
			}
			rc, err := f.Open()
			if err != nil {
				return nil, errors.New("failed to open temp.txt")
			}
			defer rc.Close()
			body, err := io.ReadAll(io.LimitReader(rc, maxUploadZipEntryBytes+1))
			if err != nil {
				return nil, errors.New("failed to read temp.txt")
			}
			if len(body) > maxUploadZipEntryBytes {
				return nil, errors.New("temp.txt is too large")
			}
			return parseJSONRecords(body)
		}
	}
	return nil, errors.New("temp.txt not found in zip")
}
