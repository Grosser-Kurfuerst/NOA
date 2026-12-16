package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/testutil"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/verify"
)

func TestExitCodeMapping(t *testing.T) {
	if exitCode(modelio.ErrInvalidArgs) != 2 || exitCode(modelio.ErrOutputExists) != 3 ||
		exitCode(modelio.ErrBlocked) != 5 || exitCode(modelio.ErrInvalid) != 4 {
		t.Fatalf("unexpected modelio exit codes")
	}
	if exitCode(verify.ErrInvalidArgs) != 2 || exitCode(verify.ErrOutputExists) != 3 ||
		exitCode(verify.ErrBlocked) != 5 || exitCode(verify.ErrInvalid) != 4 {
		t.Fatalf("unexpected verify exit codes")
	}
	if exitCode(errors.New("other")) != 4 {
		t.Fatalf("unexpected default exit code")
	}
}

func TestParseKVFormatAndCaseIDs(t *testing.T) {
	if f, name, err := parseKVFormat("F16"); err != nil || name != "f16" || f == 0 {
		t.Fatalf("f16 parse: %v %s %v", f, name, err)
	}
	if _, name, err := parseKVFormat("f32"); err != nil || name != "f32" {
		t.Fatalf("f32 parse: %s %v", name, err)
	}
	if _, _, err := parseKVFormat("q8_0"); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("q8_0 must be rejected: %v", err)
	}
	ids, err := parseCaseIDs("a,b-1,c.2")
	if err != nil || len(ids) != 3 || ids[1] != "b-1" {
		t.Fatalf("parseCaseIDs=%v err=%v", ids, err)
	}
	if _, err := parseCaseIDs(""); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("empty ids err=%v", err)
	}
	if _, err := parseCaseIDs("a,,b"); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("empty element err=%v", err)
	}
	if _, err := parseCaseIDs("a,a"); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("duplicate ids err=%v", err)
	}
}

func TestCmdInspectTinyAndOutputExists(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "tiny.gguf")
	_ = testutil.BuildTinyGGUF(t, modelPath)
	outPath := filepath.Join(dir, "inspect.json")
	if err := cmdInspect([]string{"--model", modelPath, "--out", outPath}); err != nil {
		t.Fatalf("inspect: %v", err)
	}
	if err := cmdInspect([]string{"--model", modelPath, "--out", outPath}); !errors.Is(err, modelio.ErrOutputExists) {
		t.Fatalf("inspect existing output err=%v", err)
	}
	if err := cmdInspect([]string{"--model", modelPath, "extra"}); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("inspect positional arg err=%v", err)
	}
}

func TestValidateRunThresholdsRejectsMismatch(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "tiny.gguf")
	_ = testutil.BuildTinyGGUF(t, modelPath)
	if _, err := validateRunThresholds("", modelPath, "f16", "src"); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("missing path err=%v", err)
	}
	if _, err := validateRunThresholds(filepath.Join(dir, "missing.json"), modelPath, "f16", "src"); !errors.Is(err, modelio.ErrBlocked) {
		t.Fatalf("missing file err=%v", err)
	}
}

func testFileSHA(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func writeTestJSON(t *testing.T, path string, v any) {
	t.Helper()
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	b = append(b, '\n')
	if err := os.WriteFile(path, b, 0644); err != nil {
		t.Fatal(err)
	}
}

func readTestJSON(t *testing.T, path string, dst any) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, dst); err != nil {
		t.Fatal(err)
	}
}

func refreshRunThresholdParent(t *testing.T, parent string) {
	t.Helper()
	var manifest map[string]any
	readTestJSON(t, filepath.Join(parent, "manifest.json"), &manifest)
	manifest["thresholds"] = map[string]any{"path": "thresholds.json", "sha256": testFileSHA(t, filepath.Join(parent, "thresholds.json"))}
	art := map[string]any{}
	_ = filepath.WalkDir(parent, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(parent, path)
		rel = filepath.ToSlash(rel)
		if rel == "manifest.json" || rel == "status.json" {
			return nil
		}
		art[rel] = testFileSHA(t, path)
		return nil
	})
	manifest["artifact_sha256"] = art
	writeTestJSON(t, filepath.Join(parent, "manifest.json"), manifest)
	var status map[string]any
	readTestJSON(t, filepath.Join(parent, "status.json"), &status)
	sart := map[string]any{}
	_ = filepath.WalkDir(parent, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(parent, path)
		rel = filepath.ToSlash(rel)
		if rel == "status.json" {
			return nil
		}
		sart[rel] = testFileSHA(t, path)
		return nil
	})
	status["artifacts"] = sart
	writeTestJSON(t, filepath.Join(parent, "status.json"), status)
}

func makeRunThresholdParent(t *testing.T, modelPath, sourceSHA string) (string, string) {
	t.Helper()
	parent := filepath.Join(t.TempDir(), "selfcheck-f16")
	if err := os.MkdirAll(parent, 0755); err != nil {
		t.Fatal(err)
	}
	modelSHA, err := modelio.FileSHA256(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	ids := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	pass := map[string]bool{}
	items := make([]map[string]any, 0, 10)
	for _, id := range ids {
		pass[strconv.Itoa(id)] = true
		items = append(items, map[string]any{"id": id, "pass": true})
	}
	thPath := filepath.Join(parent, "thresholds.json")
	writeTestJSON(t, thPath, map[string]any{
		"schema_version": "r1-1a-thresholds-v1", "model_sha256": modelSHA,
		"yuuka_commit": modelio.YuukaCommit, "kv_format": "f16", "primary_format_choice": "f16",
		"noa_source_sha256": sourceSHA, "seed": 42, "selfcheck_pass": true,
		"selfcheck_item_ids": ids, "selfcheck_item_pass": pass,
		"noise_envelope": map[string]any{"logits_max_abs": 0.0, "kl": 0.0},
		"T_rope":         9.5367431640625e-07, "T_rope_f16": 0.0019540786743164062, "recompute_atol": 1e-10,
		"negative_controls": map[string]bool{
			"negative_shuffle_rejected": true, "negative_sign_rejected": true,
			"same_path_deterministic": true, "top1_consistent": true,
		},
	})
	writeTestJSON(t, filepath.Join(parent, "selfcheck.json"), map[string]any{
		"schema_version": "r1-1a-selfcheck-v1", "run_id": "run1", "model_sha256": modelSHA,
		"kv_format": "f16", "seed": 42, "all_pass": true, "items": items,
	})
	writeTestJSON(t, filepath.Join(parent, "manifest.json"), map[string]any{
		"schema_version": "r1-1a-v1", "stage": "selfcheck", "run_id": "run1",
		"yuuka_commit": modelio.YuukaCommit, "noa_source_sha256": sourceSHA, "seed": 42,
		"kv_format": "f16", "model": map[string]any{"sha256": modelSHA},
		"thresholds":      map[string]any{"path": "thresholds.json", "sha256": testFileSHA(t, thPath)},
		"artifact_sha256": map[string]any{},
	})
	writeTestJSON(t, filepath.Join(parent, "status.json"), map[string]any{
		"status": "pass", "error_class": "", "failures": []string{},
		"checks": map[string]bool{
			"all_10_items_pass": true, "thresholds_published": true, "fixture_verify_pass": true,
			"artifact_hash_chain": true, "recompute_atol_fixed": true, "no_old_r0_threshold_used": true,
		},
		"artifacts": map[string]any{},
	})
	refreshRunThresholdParent(t, parent)
	return parent, thPath
}

func TestValidateRunThresholdsProvenance(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "tiny.gguf")
	_ = testutil.BuildTinyGGUF(t, modelPath)
	const sourceSHA = "source-sha-test"
	_, thPath := makeRunThresholdParent(t, modelPath, sourceSHA)
	ref, err := validateRunThresholds(thPath, modelPath, "f16", sourceSHA)
	if err != nil || ref == nil || ref.SHA256 != testFileSHA(t, thPath) {
		t.Fatalf("valid provenance rejected: %v ref=%+v", err, ref)
	}
	type mutator func(t *testing.T, parent, thPath string)
	cases := []struct {
		name string
		mut  mutator
	}{
		{"missing_parent_manifest", func(t *testing.T, parent, _ string) { _ = os.Remove(filepath.Join(parent, "manifest.json")) }},
		{"missing_parent_status", func(t *testing.T, parent, _ string) { _ = os.Remove(filepath.Join(parent, "status.json")) }},
		{"missing_parent_selfcheck", func(t *testing.T, parent, _ string) { _ = os.Remove(filepath.Join(parent, "selfcheck.json")) }},
		{"failed_selfcheck_item", func(t *testing.T, parent, _ string) {
			var sc map[string]any
			readTestJSON(t, filepath.Join(parent, "selfcheck.json"), &sc)
			items := sc["items"].([]any)
			items[0].(map[string]any)["pass"] = false
			sc["all_pass"] = false
			writeTestJSON(t, filepath.Join(parent, "selfcheck.json"), sc)
			refreshRunThresholdParent(t, parent)
		}},
		{"failed_status", func(t *testing.T, parent, _ string) {
			var st map[string]any
			readTestJSON(t, filepath.Join(parent, "status.json"), &st)
			st["status"] = "invalid"
			st["failures"] = []string{"failed"}
			writeTestJSON(t, filepath.Join(parent, "status.json"), st)
			refreshRunThresholdParent(t, parent)
		}},
		{"loosened_recompute_atol", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			readTestJSON(t, thPath, &th)
			th["recompute_atol"] = 1e-8
			writeTestJSON(t, thPath, th)
			refreshRunThresholdParent(t, parent)
		}},
		{"loosened_t_rope", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			readTestJSON(t, thPath, &th)
			th["T_rope"] = 1.9073486328125e-06
			writeTestJSON(t, thPath, th)
			refreshRunThresholdParent(t, parent)
		}},
		{"loosened_t_rope_f16", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			readTestJSON(t, thPath, &th)
			th["T_rope_f16"] = 0.0039081573486328124
			writeTestJSON(t, thPath, th)
			refreshRunThresholdParent(t, parent)
		}},
		{"negative_control_false", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			readTestJSON(t, thPath, &th)
			th["negative_controls"].(map[string]any)["negative_sign_rejected"] = false
			writeTestJSON(t, thPath, th)
			refreshRunThresholdParent(t, parent)
		}},
		{"thresholds_hash_not_in_parent", func(t *testing.T, _, thPath string) {
			var th map[string]any
			readTestJSON(t, thPath, &th)
			th["seed"] = 43
			writeTestJSON(t, thPath, th)
		}},
		{"parent_model_mismatch", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			readTestJSON(t, thPath, &th)
			th["model_sha256"] = "0000000000000000000000000000000000000000000000000000000000000000"
			writeTestJSON(t, thPath, th)
			refreshRunThresholdParent(t, parent)
		}},
		{"parent_source_mismatch", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			readTestJSON(t, thPath, &th)
			th["noa_source_sha256"] = "other-source"
			writeTestJSON(t, thPath, th)
			refreshRunThresholdParent(t, parent)
		}},
		{"parent_yuuka_mismatch", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			readTestJSON(t, thPath, &th)
			th["yuuka_commit"] = "deadbeef"
			writeTestJSON(t, thPath, th)
			refreshRunThresholdParent(t, parent)
		}},
		{"parent_format_mismatch", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			readTestJSON(t, thPath, &th)
			th["kv_format"] = "f32"
			writeTestJSON(t, thPath, th)
			refreshRunThresholdParent(t, parent)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			parent, thPath := makeRunThresholdParent(t, modelPath, sourceSHA)
			tc.mut(t, parent, thPath)
			if _, err := validateRunThresholds(thPath, modelPath, "f16", sourceSHA); err == nil {
				t.Fatalf("tampered thresholds accepted")
			} else if !errors.Is(err, modelio.ErrInvalid) && !errors.Is(err, modelio.ErrBlocked) {
				t.Fatalf("unexpected error class: %v", err)
			}
		})
	}
	// Wrong current source SHA or requested format must reject.
	_, thPath = makeRunThresholdParent(t, modelPath, sourceSHA)
	if _, err := validateRunThresholds(thPath, modelPath, "f16", "wrong-source"); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("wrong source sha err=%v", err)
	}
	if _, err := validateRunThresholds(thPath, modelPath, "f32", sourceSHA); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("wrong format err=%v", err)
	}
}
