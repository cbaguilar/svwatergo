package analytics

import (
	"strings"
	"testing"
)

func baseAudioInferenceRequest() AudioInferenceRequest {
	return AudioInferenceRequest{
		Site: "  BlueRock ",
		Model: AudioInferenceModel{
			ModelPath: " /models/audio.joblib ",
		},
		Inputs: []AudioInferenceInputItem{
			{InputID: " clip-1 ", Type: " LOCAL_PATH ", Path: " /tmp/clip.wav "},
		},
	}
}

func TestAudioInferenceRequestNormalizeDefaults(t *testing.T) {
	req := baseAudioInferenceRequest()
	req.Normalize()

	if req.Site != "bluerock" {
		t.Fatalf("expected normalized site bluerock, got %q", req.Site)
	}
	if req.Model.ModelPath != "/models/audio.joblib" {
		t.Fatalf("expected trimmed model path, got %q", req.Model.ModelPath)
	}
	if req.Batch.Mode != "async" || req.Batch.MaxItems != 512 {
		t.Fatalf("unexpected batch defaults: %+v", req.Batch)
	}
	if req.Execution.DeviceHint != "auto" {
		t.Fatalf("unexpected device hint: %q", req.Execution.DeviceHint)
	}
	if req.Model.ModelKind != "auto" {
		t.Fatalf("unexpected model kind: %q", req.Model.ModelKind)
	}
	if !req.Outputs.Predictions || !req.Outputs.Metadata || req.Outputs.Embeddings {
		t.Fatalf("unexpected output defaults: %+v", req.Outputs)
	}
	if req.Inputs[0].InputID != "clip-1" || req.Inputs[0].Type != "local_path" || req.Inputs[0].Path != "/tmp/clip.wav" {
		t.Fatalf("unexpected normalized input: %+v", req.Inputs[0])
	}
	if err := req.Validate(); err != nil {
		t.Fatalf("expected normalized request to validate, got %v", err)
	}
}

func TestAudioInferenceRequestValidationErrors(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*AudioInferenceRequest)
		want   string
	}{
		{
			name: "missing model",
			mutate: func(r *AudioInferenceRequest) {
				r.Model = AudioInferenceModel{}
			},
			want: "model.model_id",
		},
		{
			name: "missing inputs",
			mutate: func(r *AudioInferenceRequest) {
				r.Inputs = nil
			},
			want: "inputs required",
		},
		{
			name: "bad batch mode",
			mutate: func(r *AudioInferenceRequest) {
				r.Batch.Mode = "stream"
			},
			want: "batch.mode",
		},
		{
			name: "duplicate input id",
			mutate: func(r *AudioInferenceRequest) {
				r.Inputs = append(r.Inputs, AudioInferenceInputItem{InputID: "clip-1", Type: "local_path", Path: "/tmp/other.wav"})
			},
			want: "duplicate input_id",
		},
		{
			name: "bad model kind",
			mutate: func(r *AudioInferenceRequest) {
				r.Model.ModelKind = "onnx"
			},
			want: "model.model_kind",
		},
		{
			name: "upload missing staged ref",
			mutate: func(r *AudioInferenceRequest) {
				r.Inputs[0] = AudioInferenceInputItem{InputID: "clip-1", Type: "upload"}
			},
			want: "staged_ref required",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := baseAudioInferenceRequest()
			req.Normalize()
			tc.mutate(&req)
			err := req.Validate()
			if err == nil {
				t.Fatalf("expected validation error containing %q", tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("expected error containing %q, got %q", tc.want, err.Error())
			}
		})
	}
}
