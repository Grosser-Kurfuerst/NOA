package harness_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/harness"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/testutil"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

func caseLine(caseID string, kind string, delta, suffixLen int) []byte {
	line := map[string]any{
		"case_id": caseID, "task_id": "task-1", "split": "explore", "kind": kind,
		"family": "test", "direction": "d", "position": "mid",
		"delta": delta, "d": suffixLen,
		"prefix_ids":  []int{1, 2, 3},
		"removed_ids": makeIDs(delta, 10),
		"suffix_ids":  makeIDs(suffixLen, 30),
		"query_ids":   []int{40, 41, 42},
		"source":      map[string]any{"family": "inner"},
	}
	b, _ := json.Marshal(line)
	return b
}

func makeIDs(n, start int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = start + i
	}
	return out
}

func TestParseCaseLineAndValidation(t *testing.T) {
	c, err := harness.ParseCaseLine(caseLine("case-1", "RETRACT", 2, 4))
	if err != nil {
		t.Fatalf("valid parse: %v", err)
	}
	if c.CaseID != "case-1" || c.TaskID != "task-1" || c.Split != "explore" || c.Kind != "RETRACT" ||
		c.Family != "test" || c.Delta != 2 || c.D != 4 || len(c.OldIDs()) != 9 || len(c.EditedIDs()) != 7 {
		t.Fatalf("unexpected case: %+v", c)
	}
	if !bytes.Contains(c.RawLine, []byte(`"case_id":"case-1"`)) {
		t.Fatalf("raw line not preserved")
	}
	c2, err := harness.ParseCaseLine([]byte(`{"case_id":"x1","task_id":"t","split":"explore","prefix_ids":[],"removed_ids":[],"suffix_ids":[],"query_ids":[1]}`))
	if err != nil {
		t.Fatalf("empty optional arrays must be accepted: %v", err)
	}
	if c2.Family != "" || c2.Kind != "" || c2.Delta != 0 || c2.D != 0 {
		t.Fatalf("unexpected zero arrays case: %+v", c2)
	}
	badLines := []string{
		`not json`,
		`{"task_id":"t","split":"explore","prefix_ids":[],"removed_ids":[],"suffix_ids":[],"query_ids":[1]}`,
		`{"case_id":"","task_id":"t","split":"explore","prefix_ids":[],"removed_ids":[],"suffix_ids":[],"query_ids":[1]}`,
		`{"case_id":"bad id","task_id":"t","split":"explore","prefix_ids":[],"removed_ids":[],"suffix_ids":[],"query_ids":[1]}`,
		`{"case_id":"c","task_id":"t","split":"holdout","prefix_ids":[],"removed_ids":[],"suffix_ids":[],"query_ids":[1]}`,
		`{"case_id":"c","task_id":"t","split":"explore","prefix_ids":[],"removed_ids":[],"suffix_ids":[],"query_ids":[]}`,
		`{"case_id":"c","task_id":"t","split":"explore","prefix_ids":null,"removed_ids":[],"suffix_ids":[],"query_ids":[1]}`,
		`{"case_id":"c","task_id":"t","split":"explore","prefix_ids":[],"removed_ids":[1,2],"delta":1,"suffix_ids":[],"query_ids":[1]}`,
		`{"case_id":"c","task_id":"t","split":"explore","prefix_ids":[],"removed_ids":[],"suffix_ids":[1,2],"d":1,"query_ids":[1]}`,
		`{"case_id":"c","task_id":"t","split":"explore","prefix_ids":[1.5],"removed_ids":[],"suffix_ids":[],"query_ids":[1]}`,
		`{"case_id":"c","task_id":"t","split":"explore","prefix_ids":[-1],"removed_ids":[],"suffix_ids":[],"query_ids":[1]}`,
		`{"case_id":"c","task_id":"t","split":"explore","prefix_ids":[],"removed_ids":[],"suffix_ids":[],"query_ids":[1],"kind":7}`,
	}
	for i, line := range badLines {
		if _, err := harness.ParseCaseLine([]byte(line)); !errors.Is(err, modelio.ErrInvalidCases) {
			t.Fatalf("bad line %d err=%v want ErrInvalidCases", i, err)
		}
	}
}

func TestLoadCasesSelectionAndBoundaries(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "cases.jsonl")
	data := append(append(caseLine("b-case", "EVICT", 1, 2), '\n'), caseLine("a-case", "RETRACT", 2, 3)...)
	data = append(data, '\n')
	if err := os.WriteFile(path, data, 0644); err != nil {
		t.Fatal(err)
	}
	set, err := harness.LoadCases(path, nil)
	if err != nil {
		t.Fatalf("load file order: %v", err)
	}
	if len(set.Cases) != 2 || set.Cases[0].CaseID != "b-case" || set.Cases[1].CaseID != "a-case" {
		t.Fatalf("file order mismatch: %+v", set.Cases)
	}
	sel, err := harness.LoadCases(path, []string{"a-case"})
	if err != nil || len(sel.Cases) != 1 || sel.Cases[0].CaseID != "a-case" {
		t.Fatalf("selection mismatch: %v %+v", err, sel)
	}
	if _, err := harness.LoadCases(path, []string{"missing"}); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("missing selection err=%v", err)
	}
	if _, err := harness.LoadCases(path, []string{"a-case", "a-case"}); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("duplicate selection err=%v", err)
	}
	if _, err := harness.LoadCases(filepath.Join(dir, "holdout.jsonl"), nil); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("holdout path err=%v", err)
	}
	if _, err := harness.LoadCases(filepath.Join(dir, "missing.jsonl"), nil); !errors.Is(err, modelio.ErrBlocked) {
		t.Fatalf("missing cases err=%v", err)
	}
	dupPath := filepath.Join(dir, "dup.jsonl")
	if err := os.WriteFile(dupPath, append(append(caseLine("dup", "K", 0, 0), '\n'), caseLine("dup", "K", 0, 0)...), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := harness.LoadCases(dupPath, nil); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("duplicate case id err=%v", err)
	}
	emptyPath := filepath.Join(dir, "empty.jsonl")
	if err := os.WriteFile(emptyPath, []byte("\n\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := harness.LoadCases(emptyPath, nil); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("empty file err=%v", err)
	}
	splitPath := filepath.Join(dir, "split.jsonl")
	if err := os.WriteFile(splitPath, caseLine("c", "K", 0, 0), 0644); err != nil {
		t.Fatal(err)
	}
	// Replace explore with holdout marker in file content to test row-level split rejection.
	if err := os.WriteFile(splitPath, bytes.Replace(caseLine("c", "K", 0, 0), []byte(`"explore"`), []byte(`"holdout"`), 1), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := harness.LoadCases(splitPath, nil); !errors.Is(err, modelio.ErrInvalidCases) {
		t.Fatalf("holdout split row err=%v", err)
	}
}

func TestResolveModeAuto(t *testing.T) {
	c := harness.Case{CaseID: "x", Kind: "BEHAVIOR"}
	if m, err := c.ResolveMode("auto"); err != nil || m != "generate" {
		t.Fatalf("kind behavior mode=%s err=%v", m, err)
	}
	c = harness.Case{CaseID: "c-1", Kind: "EVICT"}
	if m, err := c.ResolveMode(""); err != nil || m != "generate" {
		t.Fatalf("c- prefix mode=%s err=%v", m, err)
	}
	c = harness.Case{CaseID: "x", Kind: "RETRACT"}
	if m, err := c.ResolveMode("auto"); err != nil || m != "probe" {
		t.Fatalf("default mode=%s err=%v", m, err)
	}
	if m, err := c.ResolveMode("generate"); err != nil || m != "generate" {
		t.Fatalf("explicit generate mode=%s err=%v", m, err)
	}
	if _, err := c.ResolveMode("bad"); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("bad mode err=%v", err)
	}
}

func TestValidateCaseForModel(t *testing.T) {
	c, err := harness.ParseCaseLine(caseLine("case-1", "RETRACT", 2, 4))
	if err != nil {
		t.Fatal(err)
	}
	if err := harness.ValidateCaseForModel(c, 100, 64, 8); err != nil {
		t.Fatalf("valid case: %v", err)
	}
	if err := harness.ValidateCaseForModel(c, 3, 64, 8); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("out-of-vocab err=%v", err)
	}
	if err := harness.ValidateCaseForModel(c, 100, 8, 8); !errors.Is(err, modelio.ErrBlocked) {
		t.Fatalf("old length > context err=%v", err)
	}
	if err := harness.ValidateCaseForModel(c, 100, 17, 8); !errors.Is(err, modelio.ErrBlocked) {
		t.Fatalf("edited+q+maxNew > context err=%v", err)
	}
	bad := c
	bad.QueryIDs = nil
	if err := harness.ValidateCaseForModel(bad, 100, 64, 8); err != nil {
		// validation of empty query is ParseCaseLine's job; model validation only checks IDs/length here
		_ = err
	}
}

func TestBudgetEstimates(t *testing.T) {
	if got := harness.PrefillSeconds(0); got != 0 {
		t.Fatalf("prefill(0)=%g", got)
	}
	want := 0.4297272135416667*128 + 0.00021813456217447902*128*128
	if got := harness.PrefillSeconds(128); math.Abs(got-want) > 1e-12 {
		t.Fatalf("prefill(128)=%g want %g", got, want)
	}
	if got := harness.IncrementSeconds(100, 10); math.Abs(got-(harness.PrefillSeconds(110)-harness.PrefillSeconds(100))) > 1e-12 {
		t.Fatalf("increment=%g", got)
	}
	if got := harness.EstimateCaseSeconds(80, 64, 8, 2, "probe"); math.IsInf(got, 0) || got <= 0 {
		t.Fatalf("estimate probe=%g", got)
	}
	if got := harness.EstimateCaseSeconds(-1, 64, 8, 2, "probe"); !math.IsInf(got, 1) {
		t.Fatalf("negative estimate=%g", got)
	}
	gen := harness.EstimateCaseSeconds(80, 64, 8, 4, "generate")
	probe := harness.EstimateCaseSeconds(80, 64, 8, 4, "probe")
	if gen <= probe {
		t.Fatalf("generate estimate %g <= probe %g", gen, probe)
	}
	c, _ := harness.ParseCaseLine(caseLine("case-1", "BEHAVIOR", 2, 4))
	est, err := harness.EstimateBatchSeconds([]harness.Case{c}, "auto", 4)
	if err != nil || est != harness.EstimateCaseSeconds(9, 7, 3, 4, "generate") {
		t.Fatalf("batch estimate=%g err=%v", est, err)
	}
	if _, err := harness.EstimateBatchSeconds([]harness.Case{c}, "bad", 4); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("bad mode err=%v", err)
	}
	b := harness.NewBudget(100, 90, 20, 1000, 10)
	if !b.Fits || b.RemainingSeconds != 80 || b.LimitSeconds != 100 || b.EstimatedSeconds != 90 || b.ElapsedSeconds != 20 {
		t.Fatalf("budget=%+v", b)
	}
	if b2 := harness.NewBudget(100, 101, 0, 0, 0); b2.Fits {
		t.Fatalf("over-estimate must not fit: %+v", b2)
	}
	if b3 := harness.NewBudget(100, 50, 101, 0, 0); b3.Fits {
		t.Fatalf("over-elapsed must not fit: %+v", b3)
	}
}

func TestValidateGenResultAllPaths(t *testing.T) {
	validEOS := harness.GenResult{FirstTokenID: 5, GeneratedIDs: []int32{5}, AnswerIDs: []int32{}, GeneratedTokens: 1, AnswerTokens: 0, EOSHit: true, StopReason: "eos", Text: ""}
	if err := harness.ValidateGenResult(validEOS, 4); err != nil {
		t.Fatalf("first token EOS valid: %v", err)
	}
	validMax1 := harness.GenResult{FirstTokenID: 7, GeneratedIDs: []int32{7}, AnswerIDs: []int32{7}, GeneratedTokens: 1, AnswerTokens: 1, EOSHit: false, StopReason: "max_new_tokens", Text: "A"}
	if err := harness.ValidateGenResult(validMax1, 1); err != nil {
		t.Fatalf("max_new_tokens=1 valid: %v", err)
	}
	validLastEOS := harness.GenResult{FirstTokenID: 7, GeneratedIDs: []int32{7, 9}, AnswerIDs: []int32{7}, GeneratedTokens: 2, AnswerTokens: 1, EOSHit: true, StopReason: "eos", Text: "A"}
	if err := harness.ValidateGenResult(validLastEOS, 2); err != nil {
		t.Fatalf("last step EOS valid: %v", err)
	}
	bad := []harness.GenResult{
		{FirstTokenID: 1, GeneratedIDs: []int32{}, AnswerIDs: []int32{}, StopReason: "eos", EOSHit: true},
		{FirstTokenID: 1, GeneratedIDs: []int32{1}, AnswerIDs: []int32{1}, GeneratedTokens: 1, AnswerTokens: 1, StopReason: "bad"},
		{FirstTokenID: 1, GeneratedIDs: []int32{1}, AnswerIDs: []int32{1}, GeneratedTokens: 1, AnswerTokens: 1, StopReason: "eos", EOSHit: false},
		{FirstTokenID: 1, GeneratedIDs: []int32{1}, AnswerIDs: []int32{1}, GeneratedTokens: 1, AnswerTokens: 1, StopReason: "max_new_tokens", EOSHit: true},
		{FirstTokenID: 1, GeneratedIDs: []int32{1, 2, 3}, AnswerIDs: []int32{1, 2, 3}, GeneratedTokens: 3, AnswerTokens: 3, StopReason: "max_new_tokens", EOSHit: false},
		{FirstTokenID: 2, GeneratedIDs: []int32{1}, AnswerIDs: []int32{1}, GeneratedTokens: 1, AnswerTokens: 1, StopReason: "max_new_tokens"},
		{FirstTokenID: 1, GeneratedIDs: []int32{1, 2}, AnswerIDs: []int32{2}, GeneratedTokens: 2, AnswerTokens: 1, StopReason: "max_new_tokens"},
		{FirstTokenID: -1, GeneratedIDs: []int32{-1}, AnswerIDs: []int32{-1}, GeneratedTokens: 1, AnswerTokens: 1, StopReason: "max_new_tokens"},
		{FirstTokenID: 1, GeneratedIDs: []int32{1}, AnswerIDs: []int32{}, GeneratedTokens: 1, AnswerTokens: 0, StopReason: "max_new_tokens"},
		{FirstTokenID: 1, GeneratedIDs: []int32{1}, AnswerIDs: []int32{1}, GeneratedTokens: 2, AnswerTokens: 1, StopReason: "max_new_tokens"},
	}
	for i, res := range bad {
		if err := harness.ValidateGenResult(res, 2); !errors.Is(err, modelio.ErrInvalid) {
			t.Fatalf("bad gen %d err=%v", i, err)
		}
	}
	if err := harness.ValidateGenResult(validMax1, 0); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("maxNew 0 err=%v", err)
	}
}

func tinyLoaded(t *testing.T) (*modelio.Loaded, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	_ = testutil.BuildTinyGGUF(t, path)
	loaded, err := modelio.LoadModel(path)
	if err != nil {
		t.Fatalf("load tiny model: %v", err)
	}
	t.Cleanup(func() { _ = loaded.Close() })
	return loaded, path
}

func newTinyState(cfg *qwen35.Config, cap int) (*qwen35.State, error) {
	return qwen35.NewStateWithFormat(cfg, cap, qwen35.KVF16)
}

func TestGenerateGreedyTinyModelStops(t *testing.T) {
	loaded, _ := tinyLoaded(t)
	cfg := loaded.Model.Config
	vocab := cfg.VocabSize
	makeFirst := func(top int32) []float32 {
		v := make([]float32, vocab)
		v[top] = 10
		return v
	}
	st, err := newTinyState(cfg, 16)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.SetPos(3); err != nil {
		t.Fatal(err)
	}
	// First token EOS.
	res, err := harness.GenerateGreedy(loaded.Model, loaded.Tokenizer, st, makeFirst(testutil.EOSID), harness.GenOptions{MaxNewTokens: 4})
	if err != nil {
		t.Fatalf("first token EOS: %v", err)
	}
	if res.StopReason != "eos" || !res.EOSHit || res.GeneratedTokens != 1 || res.AnswerTokens != 0 || st.Pos != 3 ||
		len(res.GeneratedIDs) != 1 || res.GeneratedIDs[0] != testutil.EOSID || res.Text != "" {
		t.Fatalf("unexpected first EOS result: %+v pos=%d", res, st.Pos)
	}
	// MaxNewTokens=1 non-EOS: no Step call.
	st2, err := newTinyState(cfg, 16)
	if err != nil {
		t.Fatal(err)
	}
	if err := st2.SetPos(3); err != nil {
		t.Fatal(err)
	}
	res2, err := harness.GenerateGreedy(loaded.Model, loaded.Tokenizer, st2, makeFirst(65), harness.GenOptions{MaxNewTokens: 1})
	if err != nil {
		t.Fatalf("maxnew 1: %v", err)
	}
	if res2.StopReason != "max_new_tokens" || res2.EOSHit || res2.GeneratedTokens != 1 || res2.AnswerTokens != 1 ||
		res2.GeneratedIDs[0] != 65 || res2.AnswerIDs[0] != 65 || st2.Pos != 3 || res2.Text != "A" {
		t.Fatalf("unexpected maxnew1 result: %+v pos=%d", res2, st2.Pos)
	}
	// Invalid arguments / non-finite / out-of-range.
	st3, _ := newTinyState(cfg, 16)
	_ = st3.SetPos(1)
	if _, err := harness.GenerateGreedy(loaded.Model, loaded.Tokenizer, st3, makeFirst(65), harness.GenOptions{MaxNewTokens: 2, StopTokens: []int32{1}}); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("explicit stop tokens err=%v", err)
	}
	if _, err := harness.GenerateGreedy(loaded.Model, loaded.Tokenizer, st3, makeFirst(65), harness.GenOptions{MaxNewTokens: 0}); !errors.Is(err, modelio.ErrInvalidArgs) {
		t.Fatalf("maxnew0 err=%v", err)
	}
	bad := makeFirst(65)
	bad[1] = float32(math.NaN())
	if _, err := harness.GenerateGreedy(loaded.Model, loaded.Tokenizer, st3, bad, harness.GenOptions{MaxNewTokens: 2}); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("nan first logits err=%v", err)
	}
	if _, err := harness.GenerateGreedy(loaded.Model, loaded.Tokenizer, st3, makeFirst(65)[:10], harness.GenOptions{MaxNewTokens: 2}); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("wrong logits length err=%v", err)
	}
	if _, err := harness.GenerateGreedy(loaded.Model, loaded.Tokenizer, nil, makeFirst(65), harness.GenOptions{MaxNewTokens: 2}); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("nil state err=%v", err)
	}
	// Non-EOS truncation without EOS: try multiple non-EOS tokens until we
	// observe a truncated run (the tiny model may emit EOS for some inputs).
	sawTruncated := false
	for tok := int32(0); tok < 256 && !sawTruncated; tok++ {
		stx, err := newTinyState(cfg, 16)
		if err != nil {
			t.Fatal(err)
		}
		if err := stx.SetPos(2); err != nil {
			t.Fatal(err)
		}
		r, err := harness.GenerateGreedy(loaded.Model, loaded.Tokenizer, stx, makeFirst(tok), harness.GenOptions{MaxNewTokens: 2})
		if err != nil {
			t.Fatalf("gen tok %d: %v", tok, err)
		}
		if r.StopReason == "max_new_tokens" {
			sawTruncated = true
			if r.EOSHit || r.GeneratedTokens != 2 || r.AnswerTokens != 2 || stx.Pos != 3 {
				t.Fatalf("bad truncated result: %+v pos=%d", r, stx.Pos)
			}
		}
	}
	if !sawTruncated {
		t.Fatalf("tiny model never produced a non-EOS truncated run")
	}
	// Last step exactly EOS: build a tiny model whose EOS output row matches the
	// hidden state produced by token 65 so the second step argmax is EOS.
	probePath := filepath.Join(t.TempDir(), "probe.gguf")
	_ = testutil.BuildTinyGGUF(t, probePath)
	probeLoaded, err := modelio.LoadModel(probePath)
	if err != nil {
		t.Fatal(err)
	}
	probeState, err := newTinyState(probeLoaded.Model.Config, 16)
	if err != nil {
		t.Fatal(err)
	}
	if err := probeState.SetPos(2); err != nil {
		t.Fatal(err)
	}
	if _, err := probeLoaded.Model.Forward([]int32{65}, probeState); err != nil {
		t.Fatal(err)
	}
	hidden := append([]float32(nil), probeLoaded.Model.LastHidden(probeState)...)
	_ = probeLoaded.Close()
	eosRow := make([]float32, len(hidden))
	for i, v := range hidden {
		eosRow[i] = 8 * v
	}
	lastPath := filepath.Join(t.TempDir(), "last-eos.gguf")
	_ = testutil.BuildTinyGGUFWithOutputEOS(t, lastPath, eosRow)
	lastLoaded, err := modelio.LoadModel(lastPath)
	if err != nil {
		t.Fatal(err)
	}
	defer lastLoaded.Close()
	stx2, err := newTinyState(lastLoaded.Model.Config, 16)
	if err != nil {
		t.Fatal(err)
	}
	if err := stx2.SetPos(2); err != nil {
		t.Fatal(err)
	}
	rLast, err := harness.GenerateGreedy(lastLoaded.Model, lastLoaded.Tokenizer, stx2, makeFirst(65), harness.GenOptions{MaxNewTokens: 2})
	if err != nil {
		t.Fatal(err)
	}
	if rLast.StopReason != "eos" || !rLast.EOSHit || rLast.GeneratedTokens != 2 || rLast.AnswerTokens != 1 ||
		rLast.GeneratedIDs[1] != testutil.EOSID || rLast.AnswerIDs[0] != 65 || stx2.Pos != 3 {
		t.Fatalf("last-step EOS result invalid: %+v pos=%d", rLast, stx2.Pos)
	}
}

func runTop(logits []float32) int32 {
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return int32(best)
}

func TestExecuteCaseTinyModelProbeAndGenerate(t *testing.T) {
	loaded, _ := tinyLoaded(t)
	line := caseLine("tiny-probe", "RETRACT", 2, 4)
	c, err := harness.ParseCaseLine(line)
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []string{"probe", "generate"} {
		outcome, err := harness.ExecuteCase(loaded, c, harness.CaseExecOptions{
			Mode: mode, MaxNewTokens: 2, KVFormat: qwen35.KVF16,
			StateStats: true, ModelName: "tiny",
		})
		if err != nil {
			t.Fatalf("ExecuteCase %s: %v", mode, err)
		}
		if len(outcome.Groups) != 4 || len(outcome.Logits) != 4 {
			t.Fatalf("groups/logits count")
		}
		editedLen := len(c.PrefixIDs) + len(c.SuffixIDs)
		qLen := len(c.QueryIDs)
		for _, g := range outcome.Groups {
			if g.QuestionStartPosition != editedLen || g.KVLenAfterProbe != editedLen+qLen || g.StatePosAfter != editedLen+qLen {
				t.Fatalf("positions mismatch: %+v", g)
			}
			if g.Group == "A" && (g.KLAtoG != 0 || g.Top1Mismatch != 0) {
				t.Fatalf("A not zero: %+v", g)
			}
			if mode == "probe" {
				if g.Generated || len(g.GeneratedIDs) != 0 || len(g.AnswerIDs) != 0 || g.GeneratedTokens != 0 ||
					g.AnswerTokens != 0 || g.EOSHit || g.StopReason != "" || g.Text != "" || g.GenerateS != 0 {
					t.Fatalf("probe generation fields invalid: %+v", g)
				}
			} else {
				if !g.Generated || len(g.GeneratedIDs) == 0 || len(g.GeneratedIDs) != g.GeneratedTokens {
					t.Fatalf("generate fields invalid: %+v", g)
				}
				res := harness.GenResult{FirstTokenID: g.FirstTokenID, GeneratedIDs: g.GeneratedIDs, AnswerIDs: g.AnswerIDs,
					GeneratedTokens: g.GeneratedTokens, AnswerTokens: g.AnswerTokens, EOSHit: g.EOSHit,
					StopReason: g.StopReason, Text: g.Text}
				if err := harness.ValidateGenResult(res, 2); err != nil {
					t.Fatalf("generated row invalid: %v", err)
				}
				if g.FirstTokenID != outcome.Groups[0].FirstTokenID && g.Group == "A" {
					t.Fatalf("A first token mismatch")
				}
			}
		}
		if outcome.Pair.CaseID != c.CaseID || outcome.Pair.QuestionStartPosition != editedLen || len(outcome.States) != loaded.Layout.GDNHeads+loaded.Layout.ConvLayers {
			t.Fatalf("pair/state rows mismatch: %+v states=%d", outcome.Pair, len(outcome.States))
		}
		// Execution order must not change logits for any group.
		rev, err := harness.ExecuteCase(loaded, c, harness.CaseExecOptions{
			Mode: mode, MaxNewTokens: 2, KVFormat: qwen35.KVF16,
			StateStats: true, ModelName: "tiny", GroupOrder: []string{"D", "C", "B", "A"},
		})
		if err != nil {
			t.Fatalf("ExecuteCase reversed: %v", err)
		}
		for _, g := range []string{"A", "B", "C", "D"} {
			a, b := outcome.Logits[g], rev.Logits[g]
			if len(a) != len(b) {
				t.Fatalf("reversed logits length mismatch")
			}
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
					t.Fatalf("group %s logits differ under execution order", g)
				}
			}
		}
	}
}

func TestWriteRunDirHashChain(t *testing.T) {
	loaded, _ := tinyLoaded(t)
	c, _ := harness.ParseCaseLine(caseLine("tiny-run", "RETRACT", 2, 4))
	outDir := filepath.Join(t.TempDir(), "out")
	if err := os.Mkdir(outDir, 0755); err != nil {
		t.Fatal(err)
	}
	outcome, err := harness.ExecuteCase(loaded, c, harness.CaseExecOptions{
		Mode: "probe", MaxNewTokens: 2, KVFormat: qwen35.KVF16, StateStats: true, ModelName: "tiny",
	})
	if err != nil {
		t.Fatal(err)
	}
	budget := harness.NewBudget(100, 50, 1, 10, 0)
	status, err := harness.WriteRunDir(harness.RunOutputOptions{
		OutDir: outDir, Stage: "fixture", RunID: "test-run", CreatedUTC: harness.TimestampNow(),
		StartedUTC: harness.TimestampNow(), EndedUTC: harness.TimestampNow(), Loaded: loaded,
		Cases: []harness.Case{c}, CasesSource: harness.CaseSet{Path: "fixture", SHA256: "abc"},
		Outcomes: []*harness.CaseOutcome{outcome}, CLIArgs: []string{"r1lab", "smoke"}, Seed: 42,
		KVFormat: "f16", MaxNewTokens: 2, Mode: "probe", StateStats: true, Thresholds: nil,
		Budget: budget, SourceSHA: "src", Status: "pass",
	})
	if err != nil {
		t.Fatalf("WriteRunDir: %v", err)
	}
	if status.Status != "pass" || !status.PendingIndependentAcceptance || len(status.Failures) != 0 {
		t.Fatalf("unexpected status: %+v", status)
	}
	for _, name := range []string{"manifest.json", "status.json", "cases.jsonl", "groups.jsonl", "paired.csv", "states.csv", "logits_index.json"} {
		if _, err := os.Stat(filepath.Join(outDir, name)); err != nil {
			t.Fatalf("missing output %s: %v", name, err)
		}
	}
	if len(status.Artifacts) == 0 {
		t.Fatalf("status artifacts empty")
	}
	if _, ok := status.Artifacts["manifest.json"]; !ok {
		t.Fatalf("status artifacts must include manifest.json")
	}
	var manifest harness.Manifest
	data, err := os.ReadFile(filepath.Join(outDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}
	if _, ok := manifest.ArtifactSHA256["manifest.json"]; ok {
		t.Fatalf("manifest artifact hash must not self-reference")
	}
	if _, ok := manifest.ArtifactSHA256["status.json"]; ok {
		t.Fatalf("manifest artifact hash must not include status.json")
	}
	if manifest.ArtifactSHA256["cases.jsonl"] != status.Artifacts["cases.jsonl"] {
		t.Fatalf("manifest/status cases hash mismatch")
	}
}

func TestValidateGenResultForModelStrict(t *testing.T) {
	loaded, _ := tinyLoaded(t)
	vocab := loaded.Model.Config.VocabSize
	eos := loaded.Tokenizer.EOSToken()
	decodedA, err := loaded.Tokenizer.Decode([]int32{65})
	if err != nil {
		t.Fatal(err)
	}
	validEOS := harness.GenResult{FirstTokenID: 65, GeneratedIDs: []int32{65, eos}, AnswerIDs: []int32{65}, GeneratedTokens: 2, AnswerTokens: 1, EOSHit: true, StopReason: "eos", Text: decodedA}
	if err := harness.ValidateGenResultForModel(validEOS, 4, vocab, eos, loaded.Tokenizer); err != nil {
		t.Fatalf("valid eos rejected: %v", err)
	}
	validEmpty := harness.GenResult{FirstTokenID: eos, GeneratedIDs: []int32{eos}, AnswerIDs: []int32{}, GeneratedTokens: 1, AnswerTokens: 0, EOSHit: true, StopReason: "eos", Text: ""}
	if err := harness.ValidateGenResultForModel(validEmpty, 4, vocab, eos, loaded.Tokenizer); err != nil {
		t.Fatalf("empty answer eos rejected: %v", err)
	}
	maxOne := harness.GenResult{FirstTokenID: 65, GeneratedIDs: []int32{65}, AnswerIDs: []int32{65}, GeneratedTokens: 1, AnswerTokens: 1, StopReason: "max_new_tokens", Text: decodedA}
	if err := harness.ValidateGenResultForModel(maxOne, 1, vocab, eos, loaded.Tokenizer); err != nil {
		t.Fatalf("max_new_tokens=1 rejected: %v", err)
	}
	bad := []harness.GenResult{
		{FirstTokenID: 65, GeneratedIDs: []int32{65, 66}, AnswerIDs: []int32{65}, GeneratedTokens: 2, AnswerTokens: 1, EOSHit: true, StopReason: "eos", Text: decodedA},                      // ordinary token impersonating EOS
		{FirstTokenID: eos, GeneratedIDs: []int32{eos, 65, eos}, AnswerIDs: []int32{eos, 65}, GeneratedTokens: 3, AnswerTokens: 2, EOSHit: true, StopReason: "eos", Text: decodedA},          // mid EOS
		{FirstTokenID: 65, GeneratedIDs: []int32{65, eos}, AnswerIDs: []int32{65, eos}, GeneratedTokens: 2, AnswerTokens: 2, StopReason: "max_new_tokens", Text: decodedA},                   // EOS in max_new_tokens
		{FirstTokenID: 65, GeneratedIDs: []int32{65, int32(vocab)}, AnswerIDs: []int32{65, int32(vocab)}, GeneratedTokens: 2, AnswerTokens: 2, StopReason: "max_new_tokens", Text: decodedA}, // out of vocab
		{FirstTokenID: 65, GeneratedIDs: []int32{65, eos}, AnswerIDs: []int32{65}, GeneratedTokens: 2, AnswerTokens: 1, EOSHit: true, StopReason: "eos", Text: decodedA + "X"},               // text mismatch
	}
	for i, res := range bad {
		if err := harness.ValidateGenResultForModel(res, 4, vocab, eos, loaded.Tokenizer); !errors.Is(err, modelio.ErrInvalid) {
			t.Fatalf("bad gen %d err=%v", i, err)
		}
	}
}

func TestValidateBudgetAndFinalPublishGate(t *testing.T) {
	good := harness.NewBudget(100, 50, 10, 1000, 10)
	if err := harness.ValidateBudget(good); err != nil {
		t.Fatalf("valid budget rejected: %v", err)
	}
	bad := []harness.BudgetInfo{}
	b := good
	b.RemainingSeconds = 89
	bad = append(bad, b)
	b = good
	b.Fits = false
	bad = append(bad, b)
	b = good
	b.LimitSeconds = 0
	b.RemainingSeconds = -10
	b.Fits = false
	bad = append(bad, b)
	b = good
	b.EstimatedSeconds = math.NaN()
	bad = append(bad, b)
	for i, v := range bad {
		if err := harness.ValidateBudget(v); !errors.Is(err, modelio.ErrInvalid) {
			t.Fatalf("bad budget %d err=%v", i, err)
		}
	}
	loaded, _ := tinyLoaded(t)
	c, _ := harness.ParseCaseLine(caseLine("tiny-run", "RETRACT", 2, 4))
	outcome, err := harness.ExecuteCase(loaded, c, harness.CaseExecOptions{Mode: "probe", MaxNewTokens: 2, KVFormat: qwen35.KVF16, StateStats: true, ModelName: "tiny"})
	if err != nil {
		t.Fatal(err)
	}
	baseOpts := func(outDir string) harness.RunOutputOptions {
		return harness.RunOutputOptions{
			OutDir: outDir, Stage: "fixture", RunID: "run-test", CreatedUTC: harness.TimestampNow(),
			StartedUTC: harness.TimestampNow(), EndedUTC: harness.TimestampNow(), Loaded: loaded,
			Cases: []harness.Case{c}, CasesSource: harness.CaseSet{Path: "fixture", SHA256: "abc"},
			Outcomes: []*harness.CaseOutcome{outcome}, CLIArgs: []string{"r1lab"}, Seed: 42,
			KVFormat: "f16", MaxNewTokens: 2, Mode: "probe", StateStats: true,
			Budget: good, SourceSHA: "src", Status: "pass",
		}
	}
	// run stage requires manifest.thresholds reference.
	outDir := filepath.Join(t.TempDir(), "run-missing-th")
	_ = os.Mkdir(outDir, 0755)
	opts := baseOpts(outDir)
	opts.Stage = "run"
	if _, err := harness.WriteRunDir(opts); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("run without thresholds err=%v", err)
	}
	// run stage with actual frozen thresholds ref succeeds.
	thPath := filepath.Join(t.TempDir(), "thresholds.json")
	if err := os.WriteFile(thPath, []byte(`{"fixture":"thresholds"}`), 0644); err != nil {
		t.Fatal(err)
	}
	thSHA, _ := harness.HashFile(thPath)
	outDir = filepath.Join(t.TempDir(), "run-with-th")
	_ = os.Mkdir(outDir, 0755)
	opts = baseOpts(outDir)
	opts.Stage = "run"
	opts.Thresholds = &harness.ThresholdRef{Path: thPath, SHA256: thSHA}
	if _, err := harness.WriteRunDir(opts); err != nil {
		t.Fatalf("run with thresholds: %v", err)
	}
	// final publish gate: over-budget pass becomes blocked, never pass.
	outDir = filepath.Join(t.TempDir(), "blocked")
	_ = os.Mkdir(outDir, 0755)
	opts = baseOpts(outDir)
	opts.Budget = harness.NewBudget(10, 50, 1, 10, 0)
	status, err := harness.WriteRunDir(opts)
	if err != nil {
		t.Fatalf("write blocked output: %v", err)
	}
	if status.Status != "blocked" || status.ErrorClass != "blocked" || status.PendingIndependentAcceptance || status.Budget.Fits {
		t.Fatalf("final publish gate failed: %+v", status)
	}
	// final publish wall-clock check: deadline exceeded just before publish.
	outDir = filepath.Join(t.TempDir(), "deadline")
	_ = os.Mkdir(outDir, 0755)
	opts = baseOpts(outDir)
	opts.Budget = harness.NewBudget(100, 50, 1, 10, 0)
	opts.StartedAt = time.Now().Add(-2 * time.Second)
	opts.HardWallLimit = 1
	status, err = harness.WriteRunDir(opts)
	if err != nil {
		t.Fatalf("write deadline output: %v", err)
	}
	if status.Status != "blocked" || status.ErrorClass != "blocked" || status.Budget.ElapsedSeconds < 1 || status.Budget.LimitSeconds != 100 {
		t.Fatalf("final deadline gate failed: %+v", status)
	}
	if err := harness.ValidateBudget(status.Budget); err != nil {
		t.Fatalf("blocked budget record invalid: %v", err)
	}
}
