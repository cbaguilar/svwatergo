package api_test

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/cbaguilar/svwatergo/internal/api"
	"github.com/cbaguilar/svwatergo/internal/metadata"
	"github.com/cbaguilar/svwatergo/internal/systemservice"
)

func testRouter(t *testing.T, deps api.Dependencies) *ginEngineForTest {
	t.Helper()
	if deps.Registry == nil {
		reg := systemservice.NewRegistry(map[string]systemservice.SystemManager{
			"testlocation": mgrLatest{data: map[string]any{"recordtime": "2024-06-10T12:00:00Z"}},
		})
		deps.Registry = reg
		if deps.Ingestion == nil {
			deps.Ingestion = &systemservice.DataIngestionService{Reg: reg}
		}
	}
	if deps.Metadata == nil {
		deps.Metadata = &metadata.Store{Sites: map[string]*metadata.SiteConfig{}}
	}
	return &ginEngineForTest{handler: api.SetupRouter(deps)}
}

type ginEngineForTest struct {
	handler http.Handler
}

func (g *ginEngineForTest) do(method, path, body string, headers map[string]string) *httptest.ResponseRecorder {
	var req *http.Request
	if body != "" {
		req = httptest.NewRequest(method, path, strings.NewReader(body))
	} else {
		req = httptest.NewRequest(method, path, nil)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rr := httptest.NewRecorder()
	g.handler.ServeHTTP(rr, req)
	return rr
}

func TestSecurityHeadersPresent(t *testing.T) {
	r := testRouter(t, api.Dependencies{})
	rr := r.do(http.MethodGet, "/health", "", nil)
	if rr.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rr.Code)
	}
	for _, h := range []string{"X-Content-Type-Options", "X-Frame-Options", "Referrer-Policy", "Content-Security-Policy"} {
		if rr.Header().Get(h) == "" {
			t.Fatalf("expected security header %s", h)
		}
	}
}

func TestLegacyIngestRequiresMTLSHeaders(t *testing.T) {
	r := testRouter(t, api.Dependencies{RequireIngestMTLS: true})
	rr := r.do(http.MethodPost, "/uploadSensorDataNew", `invalid json`, map[string]string{"Content-Type": "application/json"})
	if rr.Code != http.StatusForbidden {
		t.Fatalf("expected 403 without mTLS headers, got %d body=%s", rr.Code, rr.Body.String())
	}

	headers := map[string]string{
		"Content-Type":    "application/json",
		"X-Client-Verify": "SUCCESS",
		"X-Client-DN":     "CN=uploader",
		"X-Client-Serial": "01",
	}
	rr = r.do(http.MethodPost, "/uploadSensorDataNew", `invalid json`, headers)
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 after mTLS guard, got %d body=%s", rr.Code, rr.Body.String())
	}
}

func TestReadOnlyBlocksAnalyticsMutations(t *testing.T) {
	r := testRouter(t, api.Dependencies{ReadOnly: true})
	rr := r.do(http.MethodPost, "/api/v1/analytics/feature-runs", `{}`, map[string]string{"Content-Type": "application/json"})
	if rr.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 in read-only mode, got %d body=%s", rr.Code, rr.Body.String())
	}
}

func TestRangeRejectsLargeUnsampledRequest(t *testing.T) {
	r := testRouter(t, api.Dependencies{})
	start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	end := start.Add(48 * time.Hour)
	path := fmt.Sprintf("/api/v1/sites/testlocation/state?start=%s&end=%s", start.Format(time.RFC3339), end.Format(time.RFC3339))
	rr := r.do(http.MethodGet, path, "", nil)
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for >24h unsampled range, got %d body=%s", rr.Code, rr.Body.String())
	}
}

func TestRateLimitIgnoresSpoofedClientIPFromPublicPeer(t *testing.T) {
	r := testRouter(t, api.Dependencies{})
	req := httptest.NewRequest(http.MethodGet, "/api/v1/sites/testlocation/state/latest", nil)
	req.RemoteAddr = "198.51.100.10:40000" // public TEST-NET-2 address
	last := 0
	for i := 0; i < 30; i++ {
		req.Header.Set("X-SVWater-Client-IP", fmt.Sprintf("203.0.113.%d", i+1))
		rr := httptest.NewRecorder()
		r.handler.ServeHTTP(rr, req)
		last = rr.Code
	}
	if last != http.StatusTooManyRequests {
		t.Fatalf("expected spoofed headers to be ignored and request rate limited, got %d", last)
	}
}
