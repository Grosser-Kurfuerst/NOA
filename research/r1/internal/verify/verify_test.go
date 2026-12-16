package verify

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func shaHex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func fileSHA(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return shaHex(b)
}

func writeJSONFile(t *testing.T, path string, v any) {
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

func f32Bytes(v []float32) []byte {
	b := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(x))
	}
	return b
}

func testByteRune(b int) rune {
	next := 0
	for x := 0; x < 256; x++ {
		if (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255) {
			r := rune(x)
			if x == b {
				return r
			}
		} else {
			r := rune(256 + next)
			if x == b {
				return r
			}
			next++
		}
	}
	panic("unreachable")
}

func testPutU32(b *bytes.Buffer, v uint32) {
	if err := binary.Write(b, binary.LittleEndian, v); err != nil {
		panic(err)
	}
}

func testPutU64(b *bytes.Buffer, v uint64) {
	if err := binary.Write(b, binary.LittleEndian, v); err != nil {
		panic(err)
	}
}

func testPutStr(b *bytes.Buffer, s string) {
	testPutU64(b, uint64(len(s)))
	b.WriteString(s)
}

func testPutStringArray(b *bytes.Buffer, vals []string) {
	testPutU32(b, 9) // MetaArray
	testPutU32(b, 8) // MetaString
	testPutU64(b, uint64(len(vals)))
	for _, s := range vals {
		testPutStr(b, s)
	}
}

// writeTokenizerTestGGUF writes a minimal tokenizer-only GGUF (byte-level
// vocab of 257 tokens) without importing any NOA test helper package.
func writeTokenizerTestGGUF(t *testing.T, path string) {
	t.Helper()
	tokens := make([]string, 0, 257)
	for b := 0; b < 256; b++ {
		tokens = append(tokens, string(testByteRune(b)))
	}
	tokens = append(tokens, "<eos>")
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	testPutU32(&buf, 3)
	testPutU64(&buf, 0) // tensors
	testPutU64(&buf, 6) // metadata entries
	// tokenizer.ggml.model
	testPutStr(&buf, "tokenizer.ggml.model")
	testPutU32(&buf, 8)
	testPutStr(&buf, "gpt2")
	// tokenizer.ggml.pre
	testPutStr(&buf, "tokenizer.ggml.pre")
	testPutU32(&buf, 8)
	testPutStr(&buf, "qwen2")
	// tokenizer.ggml.tokens
	testPutStr(&buf, "tokenizer.ggml.tokens")
	testPutStringArray(&buf, tokens)
	// tokenizer.ggml.merges
	testPutStr(&buf, "tokenizer.ggml.merges")
	testPutStringArray(&buf, []string{})
	// tokenizer.ggml.eos_token_id
	testPutStr(&buf, "tokenizer.ggml.eos_token_id")
	testPutU32(&buf, 4)
	testPutU32(&buf, 256)
	// tokenizer.ggml.token_type
	testPutStr(&buf, "tokenizer.ggml.token_type")
	testPutU32(&buf, 9) // MetaArray
	testPutU32(&buf, 5) // MetaInt32
	testPutU64(&buf, uint64(len(tokens)))
	for i := range tokens {
		v := int32(1)
		if i == 256 {
			v = 3
		}
		testPutU32(&buf, uint32(v))
	}
	for buf.Len()%32 != 0 {
		buf.WriteByte(0)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
}

func fixtureTestIDs() []int32 {
	text := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 24)
	out := make([]int32, 88)
	for i := 0; i < 88; i++ {
		out[i] = int32(text[i])
	}
	return out
}

func fixtureLogits(extra map[int]float32) []float32 {
	out := make([]float32, 257)
	out[65] = 2
	for i, v := range extra {
		out[i] = v
	}
	return out
}

func makeFixtureDir(t *testing.T) (dir, modelPath string) {
	t.Helper()
	root := t.TempDir()
	dir = filepath.Join(root, "fixture")
	if err := os.Mkdir(dir, 0755); err != nil {
		t.Fatal(err)
	}
	modelPath = filepath.Join(root, "model.gguf")
	writeTokenizerTestGGUF(t, modelPath)
	modelSHA := fileSHA(t, modelPath)
	ids := fixtureTestIDs()
	lineObj := map[string]any{
		"case_id": fixtureCaseID, "task_id": fixtureTaskID, "split": "explore",
		"kind": fixtureKind, "family": fixtureFamily, "direction": "", "position": fixturePosition,
		"delta": fixtureCRemovedLen, "d": fixtureCSuffixLen,
		"prefix_ids":  ids[:32],
		"removed_ids": ids[32:48],
		"suffix_ids":  ids[48:80],
		"query_ids":   ids[80:88],
	}
	caseLine, err := json.Marshal(lineObj)
	if err != nil {
		t.Fatal(err)
	}
	casesData := append(append([]byte(nil), caseLine...), '\n')
	casesPath := filepath.Join(dir, "cases.jsonl")
	if err := os.WriteFile(casesPath, casesData, 0644); err != nil {
		t.Fatal(err)
	}
	logits := map[string][]float32{
		"A": fixtureLogits(nil),
		"B": fixtureLogits(map[int]float32{66: 1}),
		"C": fixtureLogits(map[int]float32{67: 1}),
		"D": fixtureLogits(map[int]float32{66: 1, 67: 1}),
	}
	cm, err := computeMetrics(logits)
	if err != nil {
		t.Fatal(err)
	}
	var entries []map[string]any
	for _, g := range []string{"A", "B", "C", "D"} {
		p := filepath.ToSlash(filepath.Join("logits", fixtureCaseID, g+".f32"))
		abs := filepath.Join(dir, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(abs), 0755); err != nil {
			t.Fatal(err)
		}
		raw := f32Bytes(logits[g])
		if err := os.WriteFile(abs, raw, 0644); err != nil {
			t.Fatal(err)
		}
		entries = append(entries, map[string]any{
			"case_id": fixtureCaseID, "group": g, "path": p, "vocab": 257, "dtype": "float32-le", "bytes": len(raw), "sha256": shaHex(raw),
		})
	}
	writeJSONFile(t, filepath.Join(dir, "logits_index.json"), entries)
	// groups.jsonl (selfcheck fixture is generate/max_new_tokens=2).
	preferred := map[string]int32{"A": cm.Top1A, "B": cm.Top1B, "C": cm.Top1C, "D": cm.Top1D}
	mismatch := map[string]int{"A": 0, "B": cm.MisB, "C": cm.MisC, "D": cm.MisD}
	kls := map[string]float64{"A": 0, "B": cm.KLB, "C": cm.KLC, "D": cm.KLD}
	var groups []map[string]any
	for _, g := range []string{"A", "B", "C", "D"} {
		groups = append(groups, map[string]any{
			"case_id": fixtureCaseID, "task_id": fixtureTaskID, "kind": fixtureKind, "group": g,
			"generated": true, "first_token_id": preferred[g], "preferred_token_A": preferred["A"],
			"top1_mismatch": mismatch[g], "kl_A_to_g": kls[g], "kl": kls[g],
			"question_start_position": fixtureCPrefixLen + fixtureCSuffixLen,
			"kv_len_after_probe":      fixtureCPrefixLen + fixtureCSuffixLen + fixtureCQueryLen,
			"state_pos_after":         fixtureCPrefixLen + fixtureCSuffixLen + fixtureCQueryLen,
			"probe_s":                 0.1, "restore_s": 0.01, "generate_s": 0.05,
			"generated_ids": []int32{65, 66}, "answer_ids": []int32{65, 66},
			"generated_tokens": 2, "answer_tokens": 2, "eos_hit": false,
			"stop_reason": "max_new_tokens", "text": "AB", "mode": "generate", "error": "",
		})
	}
	var gb strings.Builder
	for _, g := range groups {
		b, _ := json.Marshal(g)
		gb.Write(b)
		gb.WriteByte('\n')
	}
	if err := os.WriteFile(filepath.Join(dir, "groups.jsonl"), []byte(gb.String()), 0644); err != nil {
		t.Fatal(err)
	}
	// paired.csv
	pf, err := os.Create(filepath.Join(dir, "paired.csv"))
	if err != nil {
		t.Fatal(err)
	}
	w := csv.NewWriter(pf)
	_ = w.Write(pairedColumns)
	row := []string{
		fixtureTaskID, fixtureCaseID, fixtureKind, "16", "32", fixturePosition, fixtureFamily, "", "explore",
		fmtFloat(cm.KLA), fmtFloat(cm.KLB), fmtFloat(cm.KLC), fmtFloat(cm.KLD),
		strconv.Itoa(cm.MisA), strconv.Itoa(cm.MisB), strconv.Itoa(cm.MisC), strconv.Itoa(cm.MisD),
		strconv.FormatInt(int64(cm.Top1A), 10), strconv.FormatInt(int64(cm.Top1B), 10),
		strconv.FormatInt(int64(cm.Top1C), 10), strconv.FormatInt(int64(cm.Top1D), 10),
		fmtFloat(cm.KVIncrement), fmtFloat(cm.RecIncrement), fmtFloat(cm.JointIncrement),
		fmtFloat(cm.MKV), fmtFloat(cm.MS), fmtFloat(cm.Interaction), fmtFloat(cm.G), fmtFloat(cm.G),
		fmtFloat(cm.KLDToAdd), fmtFloat(cm.KLAToAdd), strconv.Itoa(cm.NegativeClamps),
		strconv.Itoa(fixtureCPrefixLen + fixtureCSuffixLen), "0.1", "0.2", "0.01", "0.02", "0.03", "0.04", "0.05", "0", "0.5", "",
	}
	_ = w.Write(row)
	w.Flush()
	if err := pf.Close(); err != nil {
		t.Fatal(err)
	}
	// states.csv: layout for TinyConfig (2 layers, interval2 => layer0 recurrent, rank1, state2, convLen6, sLen4, total 40B)
	oldRaw := make([]byte, 40)
	exactRaw := make([]byte, 40)
	for i := 0; i < 10; i++ {
		binary.LittleEndian.PutUint32(oldRaw[i*4:], math.Float32bits(float32(i+1)*0.5))
		binary.LittleEndian.PutUint32(exactRaw[i*4:], math.Float32bits(float32(i+1)*0.25))
	}
	numConv, denConv, relConv := stat3(oldRaw[0:24], exactRaw[0:24])
	numG, denG, relG := stat3(oldRaw[24:40], exactRaw[24:40])
	sf, err := os.Create(filepath.Join(dir, "states.csv"))
	if err != nil {
		t.Fatal(err)
	}
	sw := csv.NewWriter(sf)
	_ = sw.Write(stateColumns)
	_ = sw.Write([]string{fixtureCaseID, fixtureTaskID, fixtureKind, "32", "tiny", "f16", "conv", "0", "-1", fmtFloat(numConv), fmtFloat(denConv), fmtFloat(relConv)})
	_ = sw.Write([]string{fixtureCaseID, fixtureTaskID, fixtureKind, "32", "tiny", "f16", "gdn", "0", "0", fmtFloat(numG), fmtFloat(denG), fmtFloat(relG)})
	sw.Flush()
	_ = sf.Close()

	// manifest/status with hash chains
	manifest := map[string]any{
		"schema_version": "r1-1a-v1", "stage": "fixture", "run_id": "test", "created_utc": "2026-01-01T00:00:00Z",
		"model": map[string]any{
			"path": modelPath, "sha256": modelSHA, "architecture": "qwen35", "quantization": "ALL_F32",
			"config": map[string]any{
				"Architecture": "qwen35", "BlockCount": 2, "ContextLength": 100, "HiddenSize": 8, "FFNSize": 8,
				"HeadCount": 1, "KVHeadCount": 1, "HeadDim": 4, "ValueDim": 4, "RoPEDim": 2,
				"RoPESections": [4]int{1, 0, 0, 0}, "RoPEFreqBase": 10000, "RMSNormEps": 1e-5, "VocabSize": 257,
				"SSMConvKernel": 2, "SSMStateSize": 2, "SSMGroupCount": 1, "SSMTimeStepRank": 1,
				"SSMInnerSize": 2, "FullAttentionInterval": 2,
			},
			"full_layers": []int{1}, "recurrent_layers": []int{0}, "vocab_size": 257,
		},
		"tokenizer":    map[string]any{"model": "gpt2", "pre": "qwen2", "vocab": 257, "eos": 256, "template_sha256": "x"},
		"yuuka_commit": pinnedYuukaCommit, "noa_source_sha256": "src", "cli_args": []string{"selfcheck-fixture"}, "seed": 42,
		"kv_format": "f16", "max_new_tokens": 2, "mode": "generate", "state_stats": true, "share_prefix": false,
		"cases": map[string]any{
			"path": "fixture", "sha256": shaHex(caseLine), "output_sha256": shaHex(casesData),
			"case_ids": []string{fixtureCaseID}, "count": 1,
		},
		"thresholds": nil, "budget": validBudgetMap(100, 50, 1), "environment": map[string]any{},
	}
	// Compute manifest artifact hashes.
	art := map[string]string{}
	_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		rel = filepath.ToSlash(rel)
		if rel == "manifest.json" || rel == "status.json" {
			return nil
		}
		art[rel] = fileSHA(t, path)
		return nil
	})
	manifest["artifact_sha256"] = art
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), manifest)
	statusArt := map[string]string{}
	_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		rel = filepath.ToSlash(rel)
		if rel == "status.json" {
			return nil
		}
		statusArt[rel] = fileSHA(t, path)
		return nil
	})
	status := map[string]any{
		"status": "pass", "pending_independent_acceptance": true, "checks": map[string]bool{"fixture_stage": true, "files": true},
		"counts":   map[string]int{"cases": 1, "groups": 4, "paired_rows": 1, "state_rows": 2, "expected_state_rows": 2, "logit_files": 4},
		"failures": []string{}, "budget": validBudgetMap(100, 50, 1), "artifacts": statusArt, "error_class": "",
		"started_utc": "2026-01-01T00:00:00Z", "ended_utc": "2026-01-01T00:00:01Z",
	}
	writeJSONFile(t, filepath.Join(dir, "status.json"), status)
	return dir, modelPath
}

func stat3(oldRaw, exactRaw []byte) (num, den, rel float64) {
	var sd, se float64
	for i := 0; i < len(oldRaw); i += 4 {
		o := float64(math.Float32frombits(binary.LittleEndian.Uint32(oldRaw[i:])))
		e := float64(math.Float32frombits(binary.LittleEndian.Uint32(exactRaw[i:])))
		sd += (o - e) * (o - e)
		se += e * e
	}
	num, den = math.Sqrt(sd), math.Sqrt(se)
	return num, den, num / math.Max(den, 1e-8)
}

func fmtFloat(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }

func TestVerifyFixturePassAndTamperDetection(t *testing.T) {
	dir, modelPath := makeFixtureDir(t)
	resPath := filepath.Join(t.TempDir(), "verify.json")
	res, err := Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: resPath})
	if err != nil {
		t.Fatalf("verify fixture pass: %v result=%+v", err, res)
	}
	if res.Status != "pass" || len(res.Mismatches) != 0 {
		t.Fatalf("unexpected result: %+v", res)
	}
	for k, v := range res.Checks {
		if !v {
			t.Fatalf("check %s false", k)
		}
	}
	if _, err := os.Stat(resPath); err != nil {
		t.Fatalf("result file missing: %v", err)
	}
	// result-out already exists -> ErrOutputExists
	if _, err := Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: resPath}); !errors.Is(err, ErrOutputExists) {
		t.Fatalf("existing result-out err=%v", err)
	}
	// Mutually exclusive/missing tolerance arguments.
	if _, err := Run(Options{OutDir: dir, ModelPath: modelPath, ThresholdsPath: "x", RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true}); !errors.Is(err, ErrInvalidArgs) {
		t.Fatalf("both tolerances err=%v", err)
	}
	if _, err := Run(Options{OutDir: dir, ModelPath: modelPath}); !errors.Is(err, ErrInvalidArgs) {
		t.Fatalf("missing tolerance err=%v", err)
	}
	if _, err := Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: 1e-6, RecomputeAtolSet: true}); !errors.Is(err, ErrInvalidArgs) {
		t.Fatalf("relaxed atol err=%v", err)
	}

	// Tamper paired kl_B and update manifest+status artifact hashes: metric
	// recomputation must still fail with ErrInvalid.
	csvPath := filepath.Join(dir, "paired.csv")
	raw, err := os.ReadFile(csvPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(string(raw), "\n")
	cols := strings.Split(lines[1], ",")
	cols[10] = fmtFloat(0.123456) // kl_B
	lines[1] = strings.Join(cols, ",")
	if err := os.WriteFile(csvPath, []byte(strings.Join(lines, "\n")), 0644); err != nil {
		t.Fatal(err)
	}
	// Recompute manifest/status hashes so file-chain checks pass.
	var manifestObj map[string]any
	mraw, _ := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err := json.Unmarshal(mraw, &manifestObj); err != nil {
		t.Fatal(err)
	}
	// new artifacts exclude manifest/status
	newArt := map[string]any{}
	entries, _ := os.ReadDir(dir)
	_ = entries
	_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		rel = filepath.ToSlash(rel)
		if rel == "manifest.json" || rel == "status.json" {
			return nil
		}
		newArt[rel] = fileSHA(t, path)
		return nil
	})
	manifestObj["artifact_sha256"] = newArt
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), manifestObj)
	var statusObj map[string]any
	sraw, _ := os.ReadFile(filepath.Join(dir, "status.json"))
	if err := json.Unmarshal(sraw, &statusObj); err != nil {
		t.Fatal(err)
	}
	newStatusArt := map[string]any{}
	_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		rel = filepath.ToSlash(rel)
		if rel == "status.json" {
			return nil
		}
		newStatusArt[rel] = fileSHA(t, path)
		return nil
	})
	statusObj["artifacts"] = newStatusArt
	writeJSONFile(t, filepath.Join(dir, "status.json"), statusObj)
	res2Path := filepath.Join(t.TempDir(), "verify-tampered.json")
	_, err = Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: res2Path})
	if !errors.Is(err, ErrInvalid) {
		t.Fatalf("tampered metric expected ErrInvalid, got %v", err)
	}
	if _, statErr := os.Stat(res2Path); statErr != nil {
		t.Fatalf("tampered verify result not written: %v", statErr)
	}
}

func readJSON(path string, dst any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, dst)
}

func TestVerifyPureHelpers(t *testing.T) {
	dir := t.TempDir()
	cases := filepath.Join(dir, "cases.jsonl")
	if err := os.WriteFile(cases, []byte(`{"case_id":"c1","task_id":"t1","split":"explore","prefix_ids":[1],"removed_ids":[],"suffix_ids":[],"query_ids":[2]}`+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	cs, err := parseCases(cases, 4)
	if err != nil || len(cs) != 1 || cs[0].CaseID != "c1" || cs[0].Delta != 0 {
		t.Fatalf("parseCases=%+v err=%v", cs, err)
	}
	if err := os.WriteFile(cases, []byte(`{"case_id":"c1","task_id":"t1","split":"holdout","prefix_ids":[1],"removed_ids":[],"suffix_ids":[],"query_ids":[2]}`+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := parseCases(cases, 4); err == nil {
		t.Fatalf("holdout split accepted")
	}
	if err := os.WriteFile(cases, []byte(`{"case_id":"c1","task_id":"t1","split":"explore","prefix_ids":[1],"removed_ids":[],"suffix_ids":[],"query_ids":[2]}`+"\n"+`{"case_id":"c1","task_id":"t1","split":"explore","prefix_ids":[1],"removed_ids":[],"suffix_ids":[],"query_ids":[2]}`+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := parseCases(cases, 4); err == nil {
		t.Fatalf("duplicate case accepted")
	}
	if err := os.WriteFile(cases, []byte(`{"case_id":"c1","task_id":"t1","split":"explore","prefix_ids":[1],"removed_ids":[],"suffix_ids":[],"query_ids":[9]}`+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := parseCases(cases, 4); err == nil {
		t.Fatalf("out-of-vocab token accepted")
	}
	// computeMetrics analytic cases.
	a := []float32{0, 0}
	b := []float32{float32(math.Log(3)), 0}
	m, err := computeMetrics(map[string][]float32{"A": a, "B": b, "C": a, "D": a})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(m.KLB-0.5*math.Log(4.0/3.0)) > 1e-6 || m.Top1A != m.Top1C {
		t.Fatalf("computeMetrics mismatch: %+v", m)
	}
	if _, err := computeMetrics(map[string][]float32{"A": a, "B": b}); err == nil {
		t.Fatalf("missing groups accepted")
	}
	if _, err := computeMetrics(map[string][]float32{"A": {0, float32(math.NaN())}, "B": a, "C": a, "D": a}); err == nil {
		t.Fatalf("nan logits accepted")
	}
	// validateGen paths.
	validEOS := vGroup{FirstTokenID: 5, GeneratedIDs: []int32{5}, AnswerIDs: []int32{}, GeneratedTokens: 1, AnswerTokens: 0, EOSHit: true, StopReason: "eos"}
	if err := validateGen(validEOS, 4); err != nil {
		t.Fatalf("valid eos: %v", err)
	}
	validMax := vGroup{FirstTokenID: 1, GeneratedIDs: []int32{1, 2}, AnswerIDs: []int32{1, 2}, GeneratedTokens: 2, AnswerTokens: 2, StopReason: "max_new_tokens"}
	if err := validateGen(validMax, 2); err != nil {
		t.Fatalf("valid max: %v", err)
	}
	bad := []vGroup{
		{FirstTokenID: 1, GeneratedIDs: []int32{1}, AnswerIDs: []int32{1}, GeneratedTokens: 1, AnswerTokens: 1, StopReason: "eos", EOSHit: false},
		{FirstTokenID: 1, GeneratedIDs: []int32{1}, AnswerIDs: []int32{1}, GeneratedTokens: 1, AnswerTokens: 1, StopReason: "max_new_tokens", EOSHit: false},
		{FirstTokenID: 2, GeneratedIDs: []int32{1}, AnswerIDs: []int32{1}, GeneratedTokens: 1, AnswerTokens: 1, StopReason: "max_new_tokens"},
		{FirstTokenID: 1, GeneratedIDs: []int32{1, 2}, AnswerIDs: []int32{2}, GeneratedTokens: 2, AnswerTokens: 1, StopReason: "max_new_tokens"},
	}
	for i, b := range bad {
		if err := validateGen(b, 2); err == nil {
			t.Fatalf("bad gen %d accepted", i)
		}
	}
	// parseCSVMap rejects duplicate keys and wrong columns.
	csvPath := filepath.Join(dir, "x.csv")
	if err := os.WriteFile(csvPath, []byte("case_id,b\nx,1\ny,2\n"), 0644); err != nil {
		t.Fatal(err)
	}
	m2, hdr, err := parseCSVMap(csvPath)
	if err != nil || len(m2) != 2 || !headerEqual(hdr, []string{"case_id", "b"}) {
		t.Fatalf("parseCSVMap=%v %v %v", m2, hdr, err)
	}
	if err := os.WriteFile(csvPath, []byte("case_id,b\nx,1\nx,2\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := parseCSVMap(csvPath); err == nil {
		t.Fatalf("duplicate CSV key accepted")
	}
}

func validBudgetMap(limit, estimated, elapsed float64) map[string]any {
	return map[string]any{
		"limit_seconds": limit, "estimated_seconds": estimated, "elapsed_seconds": elapsed,
		"remaining_seconds": limit - elapsed, "estimation_model": "test-budget-model",
		"prefill_rate": 0.1, "decode_rate": 0.0, "fits": estimated <= limit && elapsed <= limit,
	}
}

func refreshHashes(t *testing.T, dir string) {
	t.Helper()
	var manifestObj map[string]any
	raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &manifestObj); err != nil {
		t.Fatal(err)
	}
	newArt := map[string]any{}
	err = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		rel = filepath.ToSlash(rel)
		if rel == "manifest.json" || rel == "status.json" {
			return nil
		}
		newArt[rel] = fileSHA(t, path)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	manifestObj["artifact_sha256"] = newArt
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), manifestObj)
	var statusObj map[string]any
	sraw, err := os.ReadFile(filepath.Join(dir, "status.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(sraw, &statusObj); err != nil {
		t.Fatal(err)
	}
	newStatusArt := map[string]any{}
	_ = filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		rel = filepath.ToSlash(rel)
		if rel == "status.json" {
			return nil
		}
		newStatusArt[rel] = fileSHA(t, path)
		return nil
	})
	statusObj["artifacts"] = newStatusArt
	writeJSONFile(t, filepath.Join(dir, "status.json"), statusObj)
}

func refreshParentHashes(t *testing.T, parent string) {
	t.Helper()
	var manifestObj map[string]any
	if err := readJSON(filepath.Join(parent, "manifest.json"), &manifestObj); err != nil {
		t.Fatal(err)
	}
	thSHA := fileSHA(t, filepath.Join(parent, "thresholds.json"))
	manifestObj["thresholds"] = map[string]any{"path": "thresholds.json", "sha256": thSHA}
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
		art[rel] = fileSHA(t, path)
		return nil
	})
	manifestObj["artifact_sha256"] = art
	writeJSONFile(t, filepath.Join(parent, "manifest.json"), manifestObj)
	var statusObj map[string]any
	if err := readJSON(filepath.Join(parent, "status.json"), &statusObj); err != nil {
		t.Fatal(err)
	}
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
		sart[rel] = fileSHA(t, path)
		return nil
	})
	statusObj["artifacts"] = sart
	writeJSONFile(t, filepath.Join(parent, "status.json"), statusObj)
}

func writeThresholdsParent(t *testing.T, root, modelPath, sourceSHA string) (string, string) {
	t.Helper()
	parent := filepath.Join(root, "selfcheck-f16")
	if err := os.MkdirAll(parent, 0755); err != nil {
		t.Fatal(err)
	}
	modelSHA := fileSHA(t, modelPath)
	itemIDs := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	itemPass := map[string]bool{}
	items := make([]map[string]any, 0, 10)
	for _, id := range itemIDs {
		itemPass[fmtInt(id)] = true
		items = append(items, map[string]any{"id": id, "pass": true})
	}
	thresholds := map[string]any{
		"schema_version": "r1-1a-thresholds-v1", "model_sha256": modelSHA,
		"yuuka_commit": pinnedYuukaCommit, "kv_format": "f16", "primary_format_choice": "f16",
		"noa_source_sha256": sourceSHA, "seed": 42, "selfcheck_pass": true,
		"selfcheck_item_ids": itemIDs, "selfcheck_item_pass": itemPass,
		"noise_envelope": map[string]any{"logits_max_abs": 0.0, "kl": 0.0},
		"T_rope":         verifyTRope, "T_rope_f16": verifyTRopeF16, "recompute_atol": fixedRecomputeAtol,
		"negative_controls": map[string]bool{
			"negative_shuffle_rejected": true, "negative_sign_rejected": true,
			"same_path_deterministic": true, "top1_consistent": true,
		},
	}
	thPath := filepath.Join(parent, "thresholds.json")
	writeJSONFile(t, thPath, thresholds)
	sc := map[string]any{
		"schema_version": "r1-1a-selfcheck-v1", "run_id": "run1", "model_sha256": modelSHA,
		"kv_format": "f16", "seed": 42, "all_pass": true, "items": items,
	}
	writeJSONFile(t, filepath.Join(parent, "selfcheck.json"), sc)
	manifest := map[string]any{
		"schema_version": "r1-1a-v1", "stage": "selfcheck", "run_id": "run1",
		"yuuka_commit": pinnedYuukaCommit, "noa_source_sha256": sourceSHA, "seed": 42,
		"kv_format": "f16", "model": map[string]any{"sha256": modelSHA},
		"thresholds":      map[string]any{"path": "thresholds.json", "sha256": fileSHA(t, thPath)},
		"artifact_sha256": map[string]any{},
	}
	writeJSONFile(t, filepath.Join(parent, "manifest.json"), manifest)
	status := map[string]any{
		"status": "pass", "error_class": "", "failures": []string{},
		"checks": map[string]bool{
			"all_10_items_pass": true, "thresholds_published": true, "fixture_verify_pass": true,
			"artifact_hash_chain": true, "recompute_atol_fixed": true, "no_old_r0_threshold_used": true,
		},
		"artifacts": map[string]any{},
	}
	writeJSONFile(t, filepath.Join(parent, "status.json"), status)
	refreshParentHashes(t, parent)
	return parent, thPath
}

func fmtInt(n int) string { return strconv.Itoa(n) }

func transformToExternalVerifyDir(t *testing.T, stage string) (dir, modelPath, sourcePath, thPath, root string) {
	t.Helper()
	dir, modelPath = makeFixtureDir(t)
	root = filepath.Dir(dir)
	sourcePath = filepath.Join(root, "runs", "20261215T060127Z", "b", "distance", "cases.jsonl")
	if err := os.MkdirAll(filepath.Dir(sourcePath), 0755); err != nil {
		t.Fatal(err)
	}
	casesData, err := os.ReadFile(filepath.Join(dir, "cases.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(sourcePath, casesData, 0644); err != nil {
		t.Fatal(err)
	}
	var manifestObj map[string]any
	if err := readJSON(filepath.Join(dir, "manifest.json"), &manifestObj); err != nil {
		t.Fatal(err)
	}
	manifestObj["stage"] = stage
	manifestObj["noa_source_sha256"] = "src"
	casesObj := manifestObj["cases"].(map[string]any)
	casesObj["path"] = sourcePath
	casesObj["sha256"] = shaHex(casesData)
	casesObj["output_sha256"] = shaHex(casesData)
	_, thPath = writeThresholdsParent(t, root, modelPath, "src")
	if stage == "run" {
		manifestObj["thresholds"] = map[string]any{"path": thPath, "sha256": fileSHA(t, thPath)}
	} else {
		manifestObj["thresholds"] = nil
	}
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), manifestObj)
	refreshHashes(t, dir)
	return dir, modelPath, sourcePath, thPath, root
}

func verifyWithThresholds(t *testing.T, dir, modelPath, thPath string) (*Result, error) {
	t.Helper()
	resPath := filepath.Join(t.TempDir(), "verify-thresholds.json")
	frozenRoot := filepath.Join(filepath.Dir(dir), "runs", "20261215T060127Z")
	return runWithFrozenRoot(Options{
		OutDir: dir, ModelPath: modelPath, ThresholdsPath: thPath,
		ReplayCaseCount: 0, ResultOut: resPath,
	}, frozenRoot)
}

func TestVerifyThresholdsProvenance(t *testing.T) {
	for _, stage := range []string{"smoke", "run"} {
		dir, modelPath, _, thPath, _ := transformToExternalVerifyDir(t, stage)
		res, err := verifyWithThresholds(t, dir, modelPath, thPath)
		if err != nil || res.Status != "pass" || len(res.Mismatches) != 0 {
			t.Fatalf("stage %s baseline verify failed: err=%v res=%+v", stage, err, res)
		}
	}
	cases := []struct {
		name   string
		mutate func(t *testing.T, parent, thPath string)
	}{
		{"missing_parent_manifest", func(t *testing.T, parent, _ string) {
			_ = os.Remove(filepath.Join(parent, "manifest.json"))
		}},
		{"missing_parent_status", func(t *testing.T, parent, _ string) {
			_ = os.Remove(filepath.Join(parent, "status.json"))
		}},
		{"missing_parent_selfcheck", func(t *testing.T, parent, _ string) {
			_ = os.Remove(filepath.Join(parent, "selfcheck.json"))
		}},
		{"failed_selfcheck_item", func(t *testing.T, parent, _ string) {
			var sc map[string]any
			if err := readJSON(filepath.Join(parent, "selfcheck.json"), &sc); err != nil {
				t.Fatal(err)
			}
			items := sc["items"].([]any)
			items[0].(map[string]any)["pass"] = false
			sc["all_pass"] = false
			writeJSONFile(t, filepath.Join(parent, "selfcheck.json"), sc)
			refreshParentHashes(t, parent)
		}},
		{"loosened_recompute_atol", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			if err := readJSON(thPath, &th); err != nil {
				t.Fatal(err)
			}
			th["recompute_atol"] = 1e-8
			writeJSONFile(t, thPath, th)
			refreshParentHashes(t, parent)
		}},
		{"loosened_t_rope", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			if err := readJSON(thPath, &th); err != nil {
				t.Fatal(err)
			}
			th["T_rope"] = verifyTRope * 2
			writeJSONFile(t, thPath, th)
			refreshParentHashes(t, parent)
		}},
		{"loosened_t_rope_f16", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			if err := readJSON(thPath, &th); err != nil {
				t.Fatal(err)
			}
			th["T_rope_f16"] = verifyTRopeF16 * 2
			writeJSONFile(t, thPath, th)
			refreshParentHashes(t, parent)
		}},
		{"negative_control_false", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			if err := readJSON(thPath, &th); err != nil {
				t.Fatal(err)
			}
			th["negative_controls"].(map[string]any)["same_path_deterministic"] = false
			writeJSONFile(t, thPath, th)
			refreshParentHashes(t, parent)
		}},
		{"parent_model_mismatch", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			if err := readJSON(thPath, &th); err != nil {
				t.Fatal(err)
			}
			th["model_sha256"] = strings.Repeat("0", 64)
			writeJSONFile(t, thPath, th)
			refreshParentHashes(t, parent)
		}},
		{"parent_source_mismatch", func(t *testing.T, parent, thPath string) {
			var th map[string]any
			if err := readJSON(thPath, &th); err != nil {
				t.Fatal(err)
			}
			th["noa_source_sha256"] = "other-source"
			writeJSONFile(t, thPath, th)
			refreshParentHashes(t, parent)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir, modelPath, _, thPath, _ := transformToExternalVerifyDir(t, "smoke")
			tc.mutate(t, filepath.Dir(thPath), thPath)
			res, err := verifyWithThresholds(t, dir, modelPath, thPath)
			if !errors.Is(err, ErrInvalid) {
				t.Fatalf("expected ErrInvalid, got %v res=%+v", err, res)
			}
			if res == nil {
				t.Fatalf("missing verify result")
			}
			if len(res.Mismatches) == 0 {
				t.Fatalf("expected mismatches")
			}
		})
	}
	// Run stage requires manifest.thresholds reference and matching path/sha.
	dir, modelPath, _, thPath, _ := transformToExternalVerifyDir(t, "run")
	var m map[string]any
	if err := readJSON(filepath.Join(dir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	m["thresholds"] = nil
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), m)
	refreshHashes(t, dir)
	if _, err := verifyWithThresholds(t, dir, modelPath, thPath); !errors.Is(err, ErrInvalid) {
		t.Fatalf("run missing manifest.thresholds err=%v", err)
	}
}

func TestVerifyBudgetValidation(t *testing.T) {
	baseDir, modelPath := makeFixtureDir(t)
	if _, err := Run(Options{OutDir: baseDir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true}); err != nil {
		t.Fatalf("baseline fixture failed: %v", err)
	}
	type mutator func(manifestBudget, statusBudget map[string]any)
	cases := []struct {
		name string
		mut  mutator
	}{
		{"over_budget_marked_pass", func(mb, sb map[string]any) {
			for _, b := range []map[string]any{mb, sb} {
				b["elapsed_seconds"] = 101.0
				b["remaining_seconds"] = -1.0
				b["fits"] = true
			}
		}},
		{"remaining_inconsistent", func(mb, sb map[string]any) {
			for _, b := range []map[string]any{mb, sb} {
				b["remaining_seconds"] = 98.0
			}
		}},
		{"fits_false_marked_pass", func(mb, sb map[string]any) {
			for _, b := range []map[string]any{mb, sb} {
				b["estimated_seconds"] = 150.0
				b["fits"] = false
			}
		}},
		{"manifest_status_mismatch", func(mb, sb map[string]any) {
			sb["estimated_seconds"] = 60.0
		}},
		{"missing_budget_field", func(mb, sb map[string]any) {
			delete(sb, "remaining_seconds")
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir, modelPath := makeFixtureDir(t)
			var m, st map[string]any
			if err := readJSON(filepath.Join(dir, "manifest.json"), &m); err != nil {
				t.Fatal(err)
			}
			if err := readJSON(filepath.Join(dir, "status.json"), &st); err != nil {
				t.Fatal(err)
			}
			mb := m["budget"].(map[string]any)
			sb := st["budget"].(map[string]any)
			tc.mut(mb, sb)
			writeJSONFile(t, filepath.Join(dir, "manifest.json"), m)
			writeJSONFile(t, filepath.Join(dir, "status.json"), st)
			refreshHashes(t, dir)
			_, err := Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true})
			if !errors.Is(err, ErrInvalid) {
				t.Fatalf("expected ErrInvalid, got %v", err)
			}
		})
	}
}

func dirFileHashes(t *testing.T, dir string) map[string]string {
	t.Helper()
	out := map[string]string{}
	err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, path)
		out[filepath.ToSlash(rel)] = fileSHA(t, path)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestVerifyReadOnlyAndResultOutContainment(t *testing.T) {
	dir, modelPath := makeFixtureDir(t)
	before := dirFileHashes(t, dir)
	for i := 0; i < 2; i++ {
		resPath := filepath.Join(t.TempDir(), "result.json")
		res, err := Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: resPath})
		if err != nil || res.Status != "pass" {
			t.Fatalf("verify run %d: %v", i, err)
		}
	}
	after := dirFileHashes(t, dir)
	if len(before) != len(after) {
		t.Fatalf("output dir changed after verify")
	}
	for k, v := range before {
		if after[k] != v {
			t.Fatalf("file %s changed", k)
		}
	}
	// Direct result-out inside output dir.
	inside := filepath.Join(dir, "verify-result.json")
	if _, err := Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: inside}); !errors.Is(err, ErrInvalidArgs) {
		t.Fatalf("inside result-out err=%v", err)
	}
	if _, err := os.Stat(inside); !os.IsNotExist(err) {
		t.Fatalf("inside result-out was created")
	}
	// Symlinked parent directory resolving inside.
	linkDir := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(dir, linkDir); err != nil {
		t.Fatal(err)
	}
	viaLink := filepath.Join(linkDir, "verify-result.json")
	if _, err := Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: viaLink}); !errors.Is(err, ErrInvalidArgs) {
		t.Fatalf("symlink-parent result-out err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "verify-result.json")); !os.IsNotExist(err) {
		t.Fatalf("symlink-parent result-out was created")
	}
	// Dangling symlink file target resolving inside.
	dangling := filepath.Join(t.TempDir(), "dangling-result.json")
	if err := os.Symlink(filepath.Join(dir, "dangling-target.json"), dangling); err != nil {
		t.Fatal(err)
	}
	if _, err := Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: dangling}); !errors.Is(err, ErrInvalidArgs) {
		t.Fatalf("dangling symlink result-out err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "dangling-target.json")); !os.IsNotExist(err) {
		t.Fatalf("dangling symlink target created")
	}
	after2 := dirFileHashes(t, dir)
	if len(before) != len(after2) {
		t.Fatalf("output dir changed after rejected result-outs")
	}
	for k, v := range before {
		if after2[k] != v {
			t.Fatalf("file %s changed after rejected result-out", k)
		}
	}
}

func mutateCaseLine(t *testing.T, raw []byte, mutate func(map[string]any)) []byte {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(bytes.TrimSpace(raw), &m); err != nil {
		t.Fatal(err)
	}
	mutate(m)
	out, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func mutateQueryToken(m map[string]any) {
	ids := m["query_ids"].([]any)
	ids[0] = float64(int(ids[0].(float64)) + 1)
	m["query_ids"] = ids
}

func verifyDefaultNoResultOut(t *testing.T, dir, modelPath, thPath string) (*Result, error) {
	t.Helper()
	resPath := filepath.Join(t.TempDir(), "verify-default.json")
	return Run(Options{
		OutDir: dir, ModelPath: modelPath, ThresholdsPath: thPath,
		ReplayCaseCount: 0, ResultOut: resPath,
	})
}

func TestVerifySourceBinding(t *testing.T) {
	dir, modelPath, sourcePath, thPath, root := transformToExternalVerifyDir(t, "smoke")
	if res, err := verifyWithThresholds(t, dir, modelPath, thPath); err != nil || res.Status != "pass" {
		t.Fatalf("baseline source binding failed: %v %+v", err, res)
	}
	// 1) Disallowed manifest path (temp dir with same relative suffix).
	dir, modelPath, sourcePath, thPath, root = transformToExternalVerifyDir(t, "smoke")
	tempSameSuffix := filepath.Join(t.TempDir(), "b", "distance", "cases.jsonl")
	if err := os.MkdirAll(filepath.Dir(tempSameSuffix), 0755); err != nil {
		t.Fatal(err)
	}
	sourceData, err := os.ReadFile(sourcePath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tempSameSuffix, sourceData, 0644); err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := readJSON(filepath.Join(dir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	casesObj := m["cases"].(map[string]any)
	casesObj["path"] = tempSameSuffix
	casesObj["sha256"] = shaHex(sourceData)
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), m)
	refreshHashes(t, dir)
	res, err := verifyWithThresholds(t, dir, modelPath, thPath)
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["cases_source_path"] {
		t.Fatalf("temp same-suffix path accepted: err=%v res=%+v", err, res)
	}
	// 2) Forbidden holdout path (synthetic, never read).
	dir, modelPath, _, thPath, root = transformToExternalVerifyDir(t, "smoke")
	if err := readJSON(filepath.Join(dir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	casesObj = m["cases"].(map[string]any)
	holdoutPath := filepath.Join(root, "c", "holdout.jsonl")
	if err := os.MkdirAll(filepath.Dir(holdoutPath), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(holdoutPath, []byte("synthetic-holdout\n"), 0644); err != nil {
		t.Fatal(err)
	}
	casesObj["path"] = holdoutPath
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), m)
	refreshHashes(t, dir)
	res, err = verifyWithThresholds(t, dir, modelPath, thPath)
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["cases_source_path"] {
		t.Fatalf("holdout path accepted: err=%v res=%+v", err, res)
	}
	// 3) Allowed lexical path symlink pointing outside allowed files.
	dir, modelPath, sourcePath, thPath, root = transformToExternalVerifyDir(t, "smoke")
	outside := filepath.Join(root, "outside-cases.jsonl")
	if err := os.WriteFile(outside, []byte("{}\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(sourcePath); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, sourcePath); err != nil {
		t.Fatal(err)
	}
	res, err = verifyWithThresholds(t, dir, modelPath, thPath)
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["cases_source_path"] {
		t.Fatalf("symlink outside accepted: err=%v res=%+v", err, res)
	}
	// 4) Symlink to another directory with the same relative file name.
	dir, modelPath, sourcePath, thPath, root = transformToExternalVerifyDir(t, "smoke")
	otherSameName := filepath.Join(root, "runs", "20261214T192945Z", "b", "distance", "cases.jsonl")
	if err := os.MkdirAll(filepath.Dir(otherSameName), 0755); err != nil {
		t.Fatal(err)
	}
	sourceData, err = os.ReadFile(sourcePath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(otherSameName, sourceData, 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(sourcePath); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(otherSameName, sourcePath); err != nil {
		t.Fatal(err)
	}
	res, err = verifyWithThresholds(t, dir, modelPath, thPath)
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["cases_source_path"] {
		t.Fatalf("symlink other same-name dir accepted: err=%v res=%+v", err, res)
	}
	// 5) Another R0 run ID with same relative path.
	dir, modelPath, _, thPath, root = transformToExternalVerifyDir(t, "smoke")
	otherRun := filepath.Join(root, "runs", "20261214T192945Z", "b", "distance", "cases.jsonl")
	if err := os.MkdirAll(filepath.Dir(otherRun), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(otherRun, sourceData, 0644); err != nil {
		t.Fatal(err)
	}
	if err := readJSON(filepath.Join(dir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	m["cases"].(map[string]any)["path"] = otherRun
	m["cases"].(map[string]any)["sha256"] = shaHex(sourceData)
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), m)
	refreshHashes(t, dir)
	res, err = verifyWithThresholds(t, dir, modelPath, thPath)
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["cases_source_path"] {
		t.Fatalf("other R0 run id accepted: err=%v res=%+v", err, res)
	}
	// 6) Wrong source sha in manifest.
	dir, modelPath, _, thPath, _ = transformToExternalVerifyDir(t, "smoke")
	if err := readJSON(filepath.Join(dir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	m["cases"].(map[string]any)["sha256"] = strings.Repeat("0", 64)
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), m)
	refreshHashes(t, dir)
	res, err = verifyWithThresholds(t, dir, modelPath, thPath)
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["cases_source_sha"] {
		t.Fatalf("wrong source sha accepted: err=%v res=%+v", err, res)
	}
	// 7) Source modified and manifest source sha updated -> row comparison catches.
	dir, modelPath, sourcePath, thPath, _ = transformToExternalVerifyDir(t, "smoke")
	sraw, _ := os.ReadFile(sourcePath)
	smod := mutateCaseLine(t, sraw, mutateQueryToken)
	if err := os.WriteFile(sourcePath, smod, 0644); err != nil {
		t.Fatal(err)
	}
	if err := readJSON(filepath.Join(dir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	m["cases"].(map[string]any)["sha256"] = shaHex(smod)
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), m)
	refreshHashes(t, dir)
	res, err = verifyWithThresholds(t, dir, modelPath, thPath)
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["cases_source_rows"] {
		t.Fatalf("modified source accepted: err=%v res=%+v", err, res)
	}
	// 8) Output cases modified and output hash updated -> source row comparison catches.
	dir, modelPath, _, thPath, _ = transformToExternalVerifyDir(t, "smoke")
	cpath := filepath.Join(dir, "cases.jsonl")
	craw, _ := os.ReadFile(cpath)
	cmod := mutateCaseLine(t, craw, mutateQueryToken)
	if err := os.WriteFile(cpath, cmod, 0644); err != nil {
		t.Fatal(err)
	}
	if err := readJSON(filepath.Join(dir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	m["cases"].(map[string]any)["output_sha256"] = shaHex(cmod)
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), m)
	refreshHashes(t, dir)
	res, err = verifyWithThresholds(t, dir, modelPath, thPath)
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["cases_source_rows"] {
		t.Fatalf("modified output cases accepted: err=%v res=%+v", err, res)
	}
	// 9) Temp source AND output Query Token modified with BOTH hashes synced:
	// real CLI uses the fixed default frozen root, so the temp path is rejected
	// before opening the source.
	dir, modelPath, sourcePath, thPath, _ = transformToExternalVerifyDir(t, "smoke")
	sraw, _ = os.ReadFile(sourcePath)
	smod = mutateCaseLine(t, sraw, mutateQueryToken)
	if err := os.WriteFile(sourcePath, smod, 0644); err != nil {
		t.Fatal(err)
	}
	cpath = filepath.Join(dir, "cases.jsonl")
	craw, _ = os.ReadFile(cpath)
	cmod = mutateCaseLine(t, craw, mutateQueryToken)
	if err := os.WriteFile(cpath, cmod, 0644); err != nil {
		t.Fatal(err)
	}
	if err := readJSON(filepath.Join(dir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	m["cases"].(map[string]any)["sha256"] = shaHex(smod)
	m["cases"].(map[string]any)["output_sha256"] = shaHex(cmod)
	writeJSONFile(t, filepath.Join(dir, "manifest.json"), m)
	refreshHashes(t, dir)
	res, err = verifyDefaultNoResultOut(t, dir, modelPath, thPath)
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["cases_source_path"] {
		t.Fatalf("modified temp source+output with synced hashes accepted: err=%v res=%+v", err, res)
	}
}

func TestVerifyFixtureContractAndSmokeDisguise(t *testing.T) {
	// Normal selfcheck fixture passes without published thresholds.
	dir, modelPath := makeFixtureDir(t)
	res, err := Run(Options{OutDir: dir, ModelPath: modelPath, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true})
	if err != nil || res.Status != "pass" || !res.Checks["fixture_contract"] {
		t.Fatalf("normal fixture failed: %v res=%+v", err, res)
	}
	// A smoke copy whose stage is changed to fixture and whose source+output
	// Query Token and hashes are synchronized must still be rejected.
	smokeDir, smokeModel, sourcePath, _, _ := transformToExternalVerifyDir(t, "smoke")
	sraw, err := os.ReadFile(sourcePath)
	if err != nil {
		t.Fatal(err)
	}
	smod := mutateCaseLine(t, sraw, mutateQueryToken)
	if err := os.WriteFile(sourcePath, smod, 0644); err != nil {
		t.Fatal(err)
	}
	cpath := filepath.Join(smokeDir, "cases.jsonl")
	craw, err := os.ReadFile(cpath)
	if err != nil {
		t.Fatal(err)
	}
	cmod := mutateCaseLine(t, craw, mutateQueryToken)
	if err := os.WriteFile(cpath, cmod, 0644); err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := readJSON(filepath.Join(smokeDir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	m["stage"] = "fixture"
	m["cases"].(map[string]any)["sha256"] = shaHex(smod)
	m["cases"].(map[string]any)["output_sha256"] = shaHex(cmod)
	writeJSONFile(t, filepath.Join(smokeDir, "manifest.json"), m)
	refreshHashes(t, smokeDir)
	res, err = Run(Options{OutDir: smokeDir, ModelPath: smokeModel, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: filepath.Join(t.TempDir(), "res.json")})
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["fixture_contract"] || res.Checks["cases_source_path"] {
		t.Fatalf("smoke disguised as fixture accepted: err=%v res=%+v", err, res)
	}
	// A fixture copy with modified Query Token and synchronized hashes must
	// fail the canonical fixture input/hash contract.
	fdir, fmodel := makeFixtureDir(t)
	cpath = filepath.Join(fdir, "cases.jsonl")
	craw, err = os.ReadFile(cpath)
	if err != nil {
		t.Fatal(err)
	}
	cmod = mutateCaseLine(t, craw, mutateQueryToken)
	if err := os.WriteFile(cpath, cmod, 0644); err != nil {
		t.Fatal(err)
	}
	if err := readJSON(filepath.Join(fdir, "manifest.json"), &m); err != nil {
		t.Fatal(err)
	}
	m["cases"].(map[string]any)["sha256"] = shaHex(bytes.TrimSpace(cmod))
	m["cases"].(map[string]any)["output_sha256"] = shaHex(cmod)
	writeJSONFile(t, filepath.Join(fdir, "manifest.json"), m)
	refreshHashes(t, fdir)
	res, err = Run(Options{OutDir: fdir, ModelPath: fmodel, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: filepath.Join(t.TempDir(), "res.json")})
	if !errors.Is(err, ErrInvalid) || res == nil || res.Checks["fixture_contract"] || res.Checks["cases_source_rows"] {
		t.Fatalf("tampered fixture input accepted: err=%v res=%+v", err, res)
	}
	// Contract markers: wrong source identity / origin / mode / limits / status.
	markers := []struct {
		name   string
		mutate func(t *testing.T, dir string)
	}{
		{"cases_path", func(t *testing.T, dir string) {
			var mm map[string]any
			if err := readJSON(filepath.Join(dir, "manifest.json"), &mm); err != nil {
				t.Fatal(err)
			}
			mm["cases"].(map[string]any)["path"] = "smoke"
			writeJSONFile(t, filepath.Join(dir, "manifest.json"), mm)
		}},
		{"cli_args", func(t *testing.T, dir string) {
			var mm map[string]any
			if err := readJSON(filepath.Join(dir, "manifest.json"), &mm); err != nil {
				t.Fatal(err)
			}
			mm["cli_args"] = []string{"smoke"}
			writeJSONFile(t, filepath.Join(dir, "manifest.json"), mm)
		}},
		{"mode", func(t *testing.T, dir string) {
			var mm map[string]any
			if err := readJSON(filepath.Join(dir, "manifest.json"), &mm); err != nil {
				t.Fatal(err)
			}
			mm["mode"] = "probe"
			writeJSONFile(t, filepath.Join(dir, "manifest.json"), mm)
		}},
		{"max_new_tokens", func(t *testing.T, dir string) {
			var mm map[string]any
			if err := readJSON(filepath.Join(dir, "manifest.json"), &mm); err != nil {
				t.Fatal(err)
			}
			mm["max_new_tokens"] = 4
			writeJSONFile(t, filepath.Join(dir, "manifest.json"), mm)
		}},
		{"fixture_status_marker", func(t *testing.T, dir string) {
			var st map[string]any
			if err := readJSON(filepath.Join(dir, "status.json"), &st); err != nil {
				t.Fatal(err)
			}
			delete(st["checks"].(map[string]any), "fixture_stage")
			writeJSONFile(t, filepath.Join(dir, "status.json"), st)
		}},
	}
	for _, tc := range markers {
		t.Run(tc.name, func(t *testing.T) {
			tdir, tmodel := makeFixtureDir(t)
			tc.mutate(t, tdir)
			refreshHashes(t, tdir)
			tres, terr := Run(Options{OutDir: tdir, ModelPath: tmodel, RecomputeAtol: fixedRecomputeAtol, RecomputeAtolSet: true, ResultOut: filepath.Join(t.TempDir(), "res.json")})
			if !errors.Is(terr, ErrInvalid) || tres == nil || tres.Checks["fixture_contract"] {
				t.Fatalf("fixture marker %s accepted: err=%v res=%+v", tc.name, terr, tres)
			}
		})
	}
}

func TestVerifyGenerationValidationHelper(t *testing.T) {
	decode := func(ids []int32) (string, error) {
		out := ""
		for _, id := range ids {
			if id == 65 {
				out += "A"
			}
		}
		return out, nil
	}
	validEOS := vGroup{FirstTokenID: 65, GeneratedIDs: []int32{65, 9}, AnswerIDs: []int32{65}, GeneratedTokens: 2, AnswerTokens: 1, EOSHit: true, StopReason: "eos", Text: "A"}
	if err := validateGenForModel(validEOS, 4, 100, 9, decode); err != nil {
		t.Fatalf("valid strict eos: %v", err)
	}
	validEmpty := vGroup{FirstTokenID: 9, GeneratedIDs: []int32{9}, AnswerIDs: []int32{}, GeneratedTokens: 1, AnswerTokens: 0, EOSHit: true, StopReason: "eos", Text: ""}
	if err := validateGenForModel(validEmpty, 4, 100, 9, decode); err != nil {
		t.Fatalf("valid empty answer eos: %v", err)
	}
	validMax := vGroup{FirstTokenID: 65, GeneratedIDs: []int32{65}, AnswerIDs: []int32{65}, GeneratedTokens: 1, AnswerTokens: 1, EOSHit: false, StopReason: "max_new_tokens", Text: "A"}
	if err := validateGenForModel(validMax, 1, 100, 9, decode); err != nil {
		t.Fatalf("valid max_new_tokens: %v", err)
	}
	bad := []vGroup{
		{FirstTokenID: 65, GeneratedIDs: []int32{65, 10}, AnswerIDs: []int32{65}, GeneratedTokens: 2, AnswerTokens: 1, EOSHit: true, StopReason: "eos", Text: "A"},
		{FirstTokenID: 9, GeneratedIDs: []int32{9, 65, 9}, AnswerIDs: []int32{9, 65}, GeneratedTokens: 3, AnswerTokens: 2, EOSHit: true, StopReason: "eos", Text: "A"},
		{FirstTokenID: 65, GeneratedIDs: []int32{65, 9}, AnswerIDs: []int32{65, 9}, GeneratedTokens: 2, AnswerTokens: 2, EOSHit: false, StopReason: "max_new_tokens", Text: "A"},
		{FirstTokenID: 65, GeneratedIDs: []int32{65, 100}, AnswerIDs: []int32{65}, GeneratedTokens: 2, AnswerTokens: 1, EOSHit: true, StopReason: "eos", Text: "A"},
		{FirstTokenID: 65, GeneratedIDs: []int32{65, 9}, AnswerIDs: []int32{65}, GeneratedTokens: 2, AnswerTokens: 1, EOSHit: true, StopReason: "eos", Text: "B"},
	}
	for i, g := range bad {
		if err := validateGenForModel(g, 4, 100, 9, decode); err == nil {
			t.Fatalf("bad strict gen %d accepted", i)
		}
	}
}
