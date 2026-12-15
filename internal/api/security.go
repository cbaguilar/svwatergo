package api

import (
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"
)

// securityHeaders adds conservative browser hardening headers to every API
// response. Edge proxies can add transport-level headers such as HSTS.
func securityHeaders() gin.HandlerFunc {
	return func(c *gin.Context) {
		h := c.Writer.Header()
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("X-Frame-Options", "DENY")
		h.Set("Referrer-Policy", "strict-origin-when-cross-origin")
		h.Set("Permissions-Policy", "geolocation=(), microphone=(), camera=(), payment=()")
		h.Set("Cross-Origin-Opener-Policy", "same-origin")
		h.Set("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; base-uri 'none'")
		c.Next()
	}
}

// hasVerifiedClientCert reports whether the trusted reverse proxy forwarded a
// successful client-certificate verification for this request.
func hasVerifiedClientCert(c *gin.Context) bool {
	verify := strings.ToUpper(strings.TrimSpace(c.GetHeader("X-Client-Verify")))
	dn := strings.TrimSpace(c.GetHeader("X-Client-DN"))
	serial := strings.TrimSpace(c.GetHeader("X-Client-Serial"))
	return verify == "SUCCESS" && dn != "" && serial != ""
}

func guardLegacyIngest(requireMTLS bool, handler gin.HandlerFunc) gin.HandlerFunc {
	if !requireMTLS {
		return handler
	}
	return func(c *gin.Context) {
		if !hasVerifiedClientCert(c) {
			c.JSON(http.StatusForbidden, errJSON("Forbidden", "verified client certificate required for ingestion", nil))
			return
		}
		handler(c)
	}
}
