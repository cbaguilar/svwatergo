package api

import (
	"net/http"
	"strings"
	"time"

	"github.com/cbaguilar/svwatergo/internal/analytics"
	"github.com/cbaguilar/svwatergo/internal/audio"
	"github.com/cbaguilar/svwatergo/internal/auth"
	"github.com/cbaguilar/svwatergo/internal/database"
	"github.com/cbaguilar/svwatergo/internal/grabsamples"
	"github.com/cbaguilar/svwatergo/internal/mail"
	"github.com/cbaguilar/svwatergo/internal/metadata"
	"github.com/cbaguilar/svwatergo/internal/reports"
	"github.com/cbaguilar/svwatergo/internal/systemservice"
	"github.com/cbaguilar/svwatergo/internal/users"
	"github.com/gin-contrib/cors"
	"github.com/gin-gonic/gin"
)

type Dependencies struct {
	Ingestion         *systemservice.DataIngestionService
	Registry          systemservice.Registry
	Metadata          *metadata.Store
	Auth              *auth.Auth
	ReportsStore      *reports.Store
	GrabSamplesStore  *grabsamples.Store
	AudioStore        *audio.Store
	UsersStore        *users.Store
	AnalyticsStore    *analytics.Store
	AnalyticsRunner   *analytics.Runner
	MailSender        mail.Sender
	AdminEmails       []string
	IngestDisabled    bool
	RequireIngestMTLS bool
	ReadOnly          bool
	DBClient          *database.SQLXClient
}

func SetupRouter(deps Dependencies) *gin.Engine {
	// Disable Console Color
	// gin.DisableConsoleColor()
	r := gin.New()
	r.Use(gin.Recovery())
	// Never log query strings: WebSocket auth tokens use ?access_token=...
	r.Use(gin.LoggerWithConfig(gin.LoggerConfig{SkipQueryString: true}))
	r.Use(securityHeaders())
	r.Use(cors.New(cors.Config{
		AllowOriginFunc: func(origin string) bool {
			o := strings.ToLower(strings.TrimSpace(origin))
			switch o {
			case "http://localhost:3000",
				"https://localhost:3000",
				"http://localhost:5173",
				"https://localhost:5173",
				"http://127.0.0.1:3000",
				"https://127.0.0.1:3000",
				"http://127.0.0.1:5173",
				"https://127.0.0.1:5173",
				"http://100.112.32.80:3000",
				"https://new.svwaternet.org",
				"https://svwaternet.org",
				"https://www.svwaternet.org",
				"http://svwaternet.org:3000":
				return true
			default:
				return false
			}
		},
		AllowMethods:     []string{"GET", "POST", "PUT", "DELETE", "OPTIONS"},
		AllowHeaders:     []string{"Origin", "Content-Type", "Accept", "Authorization", "X-SVWater-Backend"},
		ExposeHeaders:    []string{"Content-Length"},
		AllowCredentials: false,
		MaxAge:           12 * time.Hour,
	}))
	r.Use(apiRequestRateLimit())

	// Ping test
	r.GET("/ping", func(c *gin.Context) {
		c.String(http.StatusOK, "pong")
	})

	r.GET("/health", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{"status": "healthy"})
	})

	// Dedicated probe for Apache mTLS rollout. This stays outside the auth
	// middleware so Apache client-certificate enforcement can be tested in
	// isolation before protecting real ingest routes.
	r.POST("/api/v1/ingest/mtls-probe", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"ok": true,
		})
	})

	state := NewStateAPI(deps.Registry, deps.Metadata)
	liveState := NewLiveStateAPI(deps.Registry, deps.Metadata, deps.DBClient)
	site := NewSiteAPI(deps.Registry, deps.Metadata)
	reportsAPI := NewReportsAPI(deps.ReportsStore, deps.MailSender, deps.AdminEmails)
	grabSamplesAPI := NewGrabSamplesAPI(deps.GrabSamplesStore)
	alertFormsAPI := NewAlertFormsAPI(deps.Metadata)
	audioAPI := NewAudioAPI(deps.AudioStore)
	usersAPI := NewUsersAPI(deps.UsersStore)
	analyticsAPI := NewAnalyticsAPI(deps.AnalyticsStore, deps.AnalyticsRunner)
	eventsAPI := NewEventsAPI()
	authAPI := NewAuthAPI(deps.Auth)
	if deps.Ingestion != nil {
		deps.Ingestion.OnIngest = liveState.NotifySiteUpdated
	}

	authGroup := r.Group("/api/v1/auth")
	{
		authGroup.GET("/config", authAPI.GetConfig)
		authGroup.POST("/google/exchange", authAPI.ExchangeGoogle)
		if deps.Auth != nil {
			authGroup.GET("/me", deps.Auth.GinMiddleware(), authAPI.Me)
		} else {
			authGroup.GET("/me", authAPI.Me)
		}
	}

	v1 := r.Group("/api/v1")
	if deps.Auth != nil {
		v1.Use(deps.Auth.GinMiddleware())
	}
	{
		analyticsGroup := v1.Group("/analytics")
		disabled := func(c *gin.Context) {
			c.JSON(http.StatusServiceUnavailable, errJSON("ReadOnly", "server is in read-only mode", nil))
		}
		if deps.ReadOnly {
			analyticsGroup.POST("/feature-runs", disabled)
			analyticsGroup.POST("/pca-runs", disabled)
			registerAudioAlignRoute(analyticsGroup, analyticsAPI, disabled)
			registerAudioInferenceRoute(analyticsGroup, analyticsAPI, disabled)
		} else {
			analyticsGroup.POST("/feature-runs", analyticsAPI.CreateFeatureRun)
			analyticsGroup.POST("/pca-runs", analyticsAPI.CreatePCARun)
			registerAudioAlignRoute(analyticsGroup, analyticsAPI, nil)
			registerAudioInferenceRoute(analyticsGroup, analyticsAPI, nil)
		}
		analyticsGroup.GET("/jobs", analyticsAPI.ListJobs)
		analyticsGroup.GET("/jobs/:id", analyticsAPI.GetJob)

		audioGroup := v1.Group("/audio")
		audioGroup.GET("/sources", audioAPI.ListSources)
		audioGroup.GET("/local-file", audioAPI.PlayLocalFile)
		audioGroup.GET("/local-file/spectrogram", audioAPI.LocalFileSpectrogram)
		audioGroup.GET("/artifacts", audioAPI.ListArtifacts)
		audioGroup.GET("/artifacts/:id", audioAPI.GetArtifact)
		audioGroup.GET("/artifacts/:id/play", audioAPI.PlayArtifact)
		if deps.ReadOnly {
			disabled := func(c *gin.Context) {
				c.JSON(http.StatusServiceUnavailable, errJSON("ReadOnly", "server is in read-only mode", nil))
			}
			audioGroup.POST("/sources", disabled)
			audioGroup.POST("/artifacts", disabled)
		} else {
			audioGroup.POST("/sources", audioAPI.UpsertSource)
			audioGroup.POST("/artifacts", audioAPI.UpsertArtifact)
		}

		usersGroup := v1.Group("/users")
		usersGroupAdmin := v1.Group("/users")
		if deps.Auth != nil {
			usersGroup.Use(deps.Auth.GinRequireAdmin())
			usersGroupAdmin.Use(deps.Auth.GinRequireAdmin())
		}
		usersGroup.GET("", usersAPI.ListUsers)
		if deps.ReadOnly {
			disabled := func(c *gin.Context) {
				c.JSON(http.StatusServiceUnavailable, errJSON("ReadOnly", "server is in read-only mode", nil))
			}
			usersGroupAdmin.POST("", disabled)
			usersGroupAdmin.PUT("/:id", disabled)
			usersGroupAdmin.DELETE("/:id", disabled)
		} else {
			usersGroupAdmin.POST("", usersAPI.CreateUser)
			usersGroupAdmin.PUT("/:id", usersAPI.UpdateUser)
			usersGroupAdmin.DELETE("/:id", usersAPI.DeleteUser)
		}

		sites := v1.Group("/sites/:site")
		sites.GET("/state/latest", state.GetLatest)
		sites.GET("/state/stream", liveState.StreamLatest)
		sites.GET("/state", state.GetRange) // ?start=&end=&fields=&sample=&max_points=&smooth=&window=
		sites.GET("/metadata", site.GetMetadata)
		sites.GET("/coverage", site.GetCoverage)
		sites.GET("/series", site.GetSeries)
		sites.GET("/summary/daily", site.GetDailySummary)
		sites.GET("/forecast/next-state", site.GetNextStateForecast)
		sites.POST("/events/query", eventsAPI.QueryInterestingTimestamps)
		sites.POST("/alert-forms/pdf", alertFormsAPI.GeneratePDF)
		sites.GET("/grab-samples", grabSamplesAPI.ListGrabSamples)

		operatorReports := sites.Group("/operator-reports")
		operatorReportsAdmin := sites.Group("/operator-reports")
		grabSamplesAdmin := sites.Group("/grab-samples")
		if deps.Auth != nil {
			operatorReportsAdmin.Use(deps.Auth.GinRequireAdmin())
			grabSamplesAdmin.Use(deps.Auth.GinRequireAdmin())
		}
		if deps.ReadOnly {
			disabled := func(c *gin.Context) {
				c.JSON(http.StatusServiceUnavailable, errJSON("ReadOnly", "server is in read-only mode", nil))
			}
			operatorReportsAdmin.POST("", disabled)
			operatorReportsAdmin.PUT("/:id", disabled)
			operatorReportsAdmin.DELETE("/:id", disabled)
			grabSamplesAdmin.POST("", disabled)
			grabSamplesAdmin.PUT("/:id", disabled)
			grabSamplesAdmin.DELETE("/:id", disabled)
		} else {
			operatorReportsAdmin.POST("", reportsAPI.CreateOperatorReport)
			operatorReportsAdmin.PUT("/:id", reportsAPI.UpdateOperatorReport)
			operatorReportsAdmin.DELETE("/:id", reportsAPI.DeleteOperatorReport)
			grabSamplesAdmin.POST("", grabSamplesAPI.CreateGrabSample)
			grabSamplesAdmin.PUT("/:id", grabSamplesAPI.UpdateGrabSample)
			grabSamplesAdmin.DELETE("/:id", grabSamplesAPI.DeleteGrabSample)
		}
		operatorReports.GET("", reportsAPI.ListOperatorReports)
		operatorReports.GET("/:id", reportsAPI.GetOperatorReport)
	}

	/// This is the v0 route, which we will re-implement for backwards compatibility
	// with the old Javascript server.
	if deps.IngestDisabled {
		disabled := func(c *gin.Context) {
			c.JSON(http.StatusServiceUnavailable, errJSON("Unavailable", "ingestion is disabled", nil))
		}
		r.POST("/UploadDataNew", disabled)
		r.POST("/uploadDataNew", disabled)       // alias for legacy mirror path
		r.POST("/uploadSensorDataNew", disabled) // alias
	} else if deps.ReadOnly {
		shadowIngestion := *deps.Ingestion
		shadowIngestion.DryRun = true
		shadowIngestion.OnIngest = nil
		shadow := guardLegacyIngest(deps.RequireIngestMTLS, SaveSensorDataHandler(&shadowIngestion))
		r.POST("/UploadDataNew", shadow)
		r.POST("/uploadDataNew", shadow)       // alias for legacy mirror path
		r.POST("/uploadSensorDataNew", shadow) // alias
	} else {
		ingestHandler := guardLegacyIngest(deps.RequireIngestMTLS, SaveSensorDataHandler(deps.Ingestion))
		r.POST("/UploadDataNew", ingestHandler)
		r.POST("/uploadDataNew", ingestHandler)       // alias for legacy mirror path
		r.POST("/uploadSensorDataNew", ingestHandler) // alias
	}

	return r
}

func registerAudioAlignRoute(group *gin.RouterGroup, analyticsAPI *AnalyticsAPI, disabled gin.HandlerFunc) {
	if disabled != nil {
		group.POST("/audio-align-runs", disabled)
		return
	}
	type audioAlignCreator interface {
		CreateAudioAlignPLCRun(*gin.Context)
	}
	if h, ok := any(analyticsAPI).(audioAlignCreator); ok {
		group.POST("/audio-align-runs", h.CreateAudioAlignPLCRun)
	}
}

func registerAudioInferenceRoute(group *gin.RouterGroup, analyticsAPI *AnalyticsAPI, disabled gin.HandlerFunc) {
	if disabled != nil {
		group.POST("/audio-inference-runs", disabled)
		group.POST("/audio-inference-stage", disabled)
		return
	}
	type audioInferenceCreator interface {
		CreateAudioInferenceRun(*gin.Context)
	}
	if h, ok := any(analyticsAPI).(audioInferenceCreator); ok {
		group.POST("/audio-inference-runs", h.CreateAudioInferenceRun)
	}
	type audioInferenceStager interface {
		CreateAudioInferenceStage(*gin.Context)
	}
	if h, ok := any(analyticsAPI).(audioInferenceStager); ok {
		group.POST("/audio-inference-stage", h.CreateAudioInferenceStage)
	}
}
