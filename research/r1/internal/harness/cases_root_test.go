package harness

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
)

func testCaseLine(t *testing.T, caseID, kind string, delta, suffixLen int) []byte {
	t.Helper()
	removed := make([]int, delta)
	for i := range removed {
		removed[i] = 10 + i
	}
	suffix := make([]int, suffixLen)
	for i := range suffix {
		suffix[i] = 30 + i
	}
	obj := map[string]any{
		"case_id": caseID, "task_id": "task-" + caseID, "split": "explore",
		"kind": kind, "family": "test", "direction": "d", "position": "mid",
		"delta": delta, "d": suffixLen,
		"prefix_ids":  []int{1, 2, 3},
		"removed_ids": removed,
		"suffix_ids":  suffix,
		"query_ids":   []int{40, 41, 42},
	}
	b, err := json.Marshal(obj)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func writeSyntheticFrozenFile(t *testing.T, root, rel string, lines ...[]byte) string {
	t.Helper()
	p := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
		t.Fatal(err)
	}
	var data []byte
	for _, line := range lines {
		data = append(data, line...)
		data = append(data, '\n')
	}
	if err := os.WriteFile(p, data, 0644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestExperimentCasesPathBoundToFrozenRoot(t *testing.T) {
	root := t.TempDir()
	frozenRoot := filepath.Join(root, "runs", "20261215T060127Z")
	allowed := writeSyntheticFrozenFile(t, frozenRoot, "b/matrix/cases.jsonl", testCaseLine(t, "case-1", "RETRACT", 2, 4))
	if _, resolved, err := validateExperimentCasesPathWithRoot(allowed, frozenRoot); err != nil || resolved == "" {
		t.Fatalf("allowed path rejected: %v", err)
	}
	if set, err := loadExperimentCasesWithRoot(allowed, frozenRoot, []string{"case-1"}); err != nil || len(set.Cases) != 1 {
		t.Fatalf("loadExperimentCasesWithRoot: %v %+v", err, set)
	}
	// All five overview 4.1 explore files are accepted under the frozen root.
	for i, rel := range AllowedExperimentCaseRelPaths {
		p := writeSyntheticFrozenFile(t, frozenRoot, rel, testCaseLine(t, "case-"+string(rune('a'+i)), "RETRACT", 2, 4))
		if _, _, err := validateExperimentCasesPathWithRoot(p, frozenRoot); err != nil {
			t.Fatalf("allowed rel %s rejected: %v", rel, err)
		}
		if set, err := loadExperimentCasesWithRoot(p, frozenRoot, nil); err != nil || len(set.Cases) != 1 {
			t.Fatalf("load allowed rel %s: %v %+v", rel, err, set)
		}
	}
	// Any temporary directory with the same relative suffix must be rejected,
	// including through the real CLI entry point (default frozen root).
	tempSameSuffix := writeSyntheticFrozenFile(t, root, "tmp/b/matrix/cases.jsonl", testCaseLine(t, "case-1", "RETRACT", 2, 4))
	if _, _, err := validateExperimentCasesPathWithRoot(tempSameSuffix, frozenRoot); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("temp same-suffix path err=%v", err)
	}
	if _, _, err := ValidateExperimentCasesPath(tempSameSuffix); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("default entry temp same-suffix path err=%v", err)
	}
	// A different R0 run ID with the same relative path must be rejected.
	otherRun := writeSyntheticFrozenFile(t, root, "runs/20261214T192945Z/b/matrix/cases.jsonl", testCaseLine(t, "case-1", "RETRACT", 2, 4))
	if _, _, err := validateExperimentCasesPathWithRoot(otherRun, frozenRoot); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("other run id path err=%v", err)
	}
	// Symlink to another same-name directory must be rejected.
	otherSame := writeSyntheticFrozenFile(t, root, "other/b/matrix/cases.jsonl", testCaseLine(t, "case-1", "RETRACT", 2, 4))
	symlinkDir := filepath.Join(root, "runs", "20261215T060127Z", "supplement", "position")
	if err := os.MkdirAll(symlinkDir, 0755); err != nil {
		t.Fatal(err)
	}
	symPath := filepath.Join(symlinkDir, "cases.jsonl")
	_ = os.Remove(symPath)
	if err := os.Symlink(otherSame, symPath); err != nil {
		t.Fatal(err)
	}
	if _, _, err := validateExperimentCasesPathWithRoot(symPath, frozenRoot); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("symlink other same-name dir err=%v", err)
	}
	// Symlink to a different allowed file in the same frozen root is rejected.
	explore := writeSyntheticFrozenFile(t, frozenRoot, "c/explore.jsonl", testCaseLine(t, "case-2", "EVICT", 1, 2))
	if err := os.Remove(allowed); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(explore, allowed); err != nil {
		t.Fatal(err)
	}
	if _, _, err := validateExperimentCasesPathWithRoot(allowed, frozenRoot); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("cross-allowed symlink err=%v", err)
	}
	// Holdout path rejected before reading.
	holdout := filepath.Join(frozenRoot, "c", "holdout.jsonl")
	if _, _, err := validateExperimentCasesPathWithRoot(holdout, frozenRoot); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("holdout path err=%v", err)
	}
	// Missing allowed file is blocked.
	missingRoot := filepath.Join(root, "empty-frozen")
	if err := os.MkdirAll(missingRoot, 0755); err != nil {
		t.Fatal(err)
	}
	missing := filepath.Join(missingRoot, "supplement", "behavior", "cases.jsonl")
	if _, _, err := validateExperimentCasesPathWithRoot(missing, missingRoot); !errors.Is(err, modelio.ErrBlocked) {
		t.Fatalf("missing allowed file err=%v", err)
	}
}

func TestR1BSeventeenCaseSelectionSynthetic(t *testing.T) {
	root := t.TempDir()
	frozenRoot := filepath.Join(root, "runs", "20261215T060127Z")
	files := []struct {
		rel  string
		ids  []string
		kind string
	}{
		{"b/matrix/cases.jsonl", []string{"m04-RETRACT-dx64-p128", "m04-RETRACT-dx256-p128", "m04-RETRACT-dx1024-p128"}, "RETRACT"},
		{"b/distance/cases.jsonl", []string{"dist-t00-RETRACT-d0", "dist-t00-RETRACT-d64", "dist-t00-RETRACT-d1024", "dist-t00-EVICT-d64"}, "RETRACT"},
		{"supplement/position/cases.jsonl", []string{"pos-t19-p128-long_near", "pos-t19-p128-long_far"}, "RETRACT"},
		{"supplement/behavior/cases.jsonl", []string{"bh00-en_to_zh-d256", "bh00-zh_to_en-d256", "bh06-bare_to_json-d256", "bh06-json_to_bare-d256", "bh08-number_to_kv-d256", "bh08-kv_to_number-d256"}, "BEHAVIOR"},
		{"c/explore.jsonl", []string{"c-b7dbcd97f43c8734", "c-285531f1a59bcb6d"}, "RETRACT"},
	}
	for _, f := range files {
		lines := make([][]byte, 0, len(f.ids))
		for _, id := range f.ids {
			lines = append(lines, testCaseLine(t, id, f.kind, 2, 4))
		}
		writeSyntheticFrozenFile(t, frozenRoot, f.rel, lines...)
	}
	probe, generate := 0, 0
	total := 0
	for _, f := range files {
		p := filepath.Join(frozenRoot, filepath.FromSlash(f.rel))
		set, err := loadExperimentCasesWithRoot(p, frozenRoot, f.ids)
		if err != nil {
			t.Fatalf("select %s: %v", f.rel, err)
		}
		if len(set.Cases) != len(f.ids) {
			t.Fatalf("%s selected %d want %d", f.rel, len(set.Cases), len(f.ids))
		}
		for i, c := range set.Cases {
			if c.CaseID != f.ids[i] {
				t.Fatalf("%s order mismatch at %d: %s vs %s", f.rel, i, c.CaseID, f.ids[i])
			}
			mode, err := c.ResolveMode("auto")
			if err != nil {
				t.Fatal(err)
			}
			switch mode {
			case "probe":
				probe++
			case "generate":
				generate++
			default:
				t.Fatalf("unexpected mode %q", mode)
			}
			total++
		}
	}
	if total != 17 || probe != 9 || generate != 8 {
		t.Fatalf("17-case selection totals: total=%d probe=%d generate=%d", total, probe, generate)
	}
}

func TestRealFrozenExploreFilesAndR1BSelection(t *testing.T) {
	root, err := defaultExperimentCasesRoot()
	if err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(root); err != nil || !info.IsDir() {
		t.Skipf("frozen R0 root not available in this environment: %s", root)
	}
	files := []struct {
		rel  string
		ids  []string
		kind string
	}{
		{"b/matrix/cases.jsonl", []string{"m04-RETRACT-dx64-p128", "m04-RETRACT-dx256-p128", "m04-RETRACT-dx1024-p128"}, "RETRACT"},
		{"b/distance/cases.jsonl", []string{"dist-t00-RETRACT-d0", "dist-t00-RETRACT-d64", "dist-t00-RETRACT-d1024", "dist-t00-EVICT-d64"}, "RETRACT"},
		{"supplement/position/cases.jsonl", []string{"pos-t19-p128-long_near", "pos-t19-p128-long_far"}, "RETRACT"},
		{"supplement/behavior/cases.jsonl", []string{"bh00-en_to_zh-d256", "bh00-zh_to_en-d256", "bh06-bare_to_json-d256", "bh06-json_to_bare-d256", "bh08-number_to_kv-d256", "bh08-kv_to_number-d256"}, "BEHAVIOR"},
		{"c/explore.jsonl", []string{"c-b7dbcd97f43c8734", "c-285531f1a59bcb6d"}, "RETRACT"},
	}
	probe, generate := 0, 0
	total := 0
	for _, f := range files {
		p := filepath.Join(root, filepath.FromSlash(f.rel))
		if _, _, err := ValidateExperimentCasesPath(p); err != nil {
			t.Fatalf("real frozen explore file %s rejected: %v", f.rel, err)
		}
		set, err := LoadExperimentCases(p, f.ids)
		if err != nil {
			t.Fatalf("real frozen select %s: %v", f.rel, err)
		}
		if len(set.Cases) != len(f.ids) {
			t.Fatalf("real %s selected %d want %d", f.rel, len(set.Cases), len(f.ids))
		}
		for i, c := range set.Cases {
			if c.CaseID != f.ids[i] || c.Split != "explore" {
				t.Fatalf("real %s case %d mismatch: %+v", f.rel, i, c)
			}
			mode, err := c.ResolveMode("auto")
			if err != nil {
				t.Fatal(err)
			}
			if mode == "probe" {
				probe++
			} else if mode == "generate" {
				generate++
			}
			total++
		}
	}
	if total != 17 || probe != 9 || generate != 8 {
		t.Fatalf("real R1-1B 17-case totals: total=%d probe=%d generate=%d", total, probe, generate)
	}
}
