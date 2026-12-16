package selfcheck

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/harness"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/metrics"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/statekit"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

const fixtureMaxNewTokens = 2

// Options configures one real-model selfcheck run.
type Options struct {
	ModelPath      string
	OutDir         string
	KVFormat       qwen35.KVFormat
	FormatName     string
	Seed           int64
	MaxWallSeconds float64
	SourceSHA      string
	RunID          string
	CLIArgs        []string
	ExePath        string
}

// ItemResult is one entry of selfcheck.json items.
type ItemResult struct {
	ID           int            `json:"id"`
	Name         string         `json:"name"`
	Pass         bool           `json:"pass"`
	Raw          map[string]any `json:"raw"`
	Controls     map[string]any `json:"controls"`
	ThresholdKey string         `json:"threshold_key"`
	Notes        string         `json:"notes"`
	ElapsedS     float64        `json:"elapsed_s"`
}

// NoiseEnvelope is the frozen same-path numerical control envelope.
type NoiseEnvelope struct {
	LogitsMaxAbs float64 `json:"logits_max_abs"`
	KL           float64 `json:"kl"`
}

// FixtureInfo records fixture text/tokens hashes.
type FixtureInfo struct {
	Text        string  `json:"text"`
	TokenSHA256 string  `json:"token_sha256"`
	P           int     `json:"p"`
	X           int     `json:"x"`
	S           int     `json:"s"`
	Q           int     `json:"q"`
	PrefixIDs   []int32 `json:"prefix_ids"`
	RemovedIDs  []int32 `json:"removed_ids"`
	SuffixIDs   []int32 `json:"suffix_ids"`
	QueryIDs    []int32 `json:"query_ids"`
}

// ThresholdsFile is the frozen thresholds.json schema.
type ThresholdsFile struct {
	SchemaVersion       string            `json:"schema_version"`
	ModelSHA256         string            `json:"model_sha256"`
	YuukaCommit         string            `json:"yuuka_commit"`
	KVFormat            string            `json:"kv_format"`
	PrimaryFormatChoice string            `json:"primary_format_choice"`
	NoaSourceSHA256     string            `json:"noa_source_sha256"`
	Seed                int64             `json:"seed"`
	CreatedUTC          string            `json:"created_utc"`
	FixtureTokenSHA256  string            `json:"fixture_token_sha256"`
	SelfcheckPass       bool              `json:"selfcheck_pass"`
	SelfcheckItemIDs    []int             `json:"selfcheck_item_ids"`
	SelfcheckItemPass   map[string]bool   `json:"selfcheck_item_pass"`
	NoiseEnvelope       NoiseEnvelope     `json:"noise_envelope"`
	TRope               float64           `json:"T_rope"`
	TRopeF16            float64           `json:"T_rope_f16"`
	RecomputeAtol       float64           `json:"recompute_atol"`
	NegativeControls    map[string]bool   `json:"negative_controls"`
	Controls            map[string]any    `json:"controls"`
}

// SelfcheckFile is the parent selfcheck.json schema.
type SelfcheckFile struct {
	SchemaVersion string       `json:"schema_version"`
	RunID         string       `json:"run_id"`
	ModelPath     string       `json:"model_path"`
	ModelSHA256   string       `json:"model_sha256"`
	KVFormat      string       `json:"kv_format"`
	Seed          int64        `json:"seed"`
	CreatedUTC    string       `json:"created_utc"`
	Fixture       FixtureInfo  `json:"fixture"`
	Items         []ItemResult `json:"items"`
	AllPass       bool         `json:"all_pass"`
}

type runCtx struct {
	opts       Options
	loaded     *modelio.Loaded
	cfg        *qwen35.Config
	layout     modelio.SnapshotLayout
	format     qwen35.KVFormat
	formatName string
	P, X, S, Q []int32
	oldIDs     []int32
	editedIDs  []int32
	fixture    harness.Case
	fixtureRaw []byte
	fixtureInf FixtureInfo
	targetCap  int
	oldState   *qwen35.State
	exactState *qwen35.State
	oldRaw     []byte
	exactRaw   []byte
	oldSHA     string
	exactSHA   string
	oldPos     int
	exactPos   int
}

func bitsEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

func maxAbsDiff(a, b []float32) (float64, error) {
	if len(a) != len(b) || len(a) == 0 {
		return 0, fmt.Errorf("logits length mismatch %d vs %d", len(a), len(b))
	}
	max := 0.0
	for i := range a {
		if err := harnessFinite(a[i], "a"); err != nil {
			return 0, err
		}
		if err := harnessFinite(b[i], "b"); err != nil {
			return 0, err
		}
		d := math.Abs(float64(a[i]) - float64(b[i]))
		if d > max {
			max = d
		}
	}
	return max, nil
}

func harnessFinite(v float32, what string) error {
	f := float64(v)
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return fmt.Errorf("%s logits non-finite at value %v", what, v)
	}
	return nil
}

func top1Of(logits []float32) (int32, error) { return metrics.Top1(logits) }

func safeKL(ref, other []float32) (float64, error) {
	return metrics.KL(ref, other)
}

func kvBitsEqual(a, b []float32) bool { return bitsEqual(a, b) }

func readK(st *qwen35.State, layer, pos int, kvDim int) ([]float32, error) {
	buf := make([]float32, kvDim)
	if err := st.Pool().ReadK(layer, st.Table(), pos, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

func readV(st *qwen35.State, layer, pos int, kvDim int) ([]float32, error) {
	buf := make([]float32, kvDim)
	if err := st.Pool().ReadV(layer, st.Table(), pos, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

func (rc *runCtx) newCopyState() (*qwen35.State, error) {
	st, err := statekit.NewGroupState(rc.cfg, rc.targetCap, rc.format)
	if err != nil {
		return nil, err
	}
	if len(rc.editedIDs) > 0 {
		if err := statekit.CopyExactKV(st, rc.exactState, rc.cfg, 0, 0, len(rc.editedIDs)); err != nil {
			return nil, err
		}
	}
	raw := append([]byte(nil), rc.exactRaw...)
	if err := st.Restore(raw); err != nil {
		return nil, fmt.Errorf("restore exact snapshot: %w", err)
	}
	if err := st.SetPos(len(rc.editedIDs)); err != nil {
		return nil, err
	}
	return st, nil
}

func (rc *runCtx) stateWithRec(recOld bool) (*qwen35.State, error) {
	st, err := statekit.NewGroupState(rc.cfg, rc.targetCap, rc.format)
	if err != nil {
		return nil, err
	}
	if len(rc.editedIDs) > 0 {
		if err := statekit.CopyExactKV(st, rc.exactState, rc.cfg, 0, 0, len(rc.editedIDs)); err != nil {
			return nil, err
		}
	}
	rec := rc.exactRaw
	if recOld {
		rec = rc.oldRaw
	}
	raw := append([]byte(nil), rec...)
	if err := st.Restore(raw); err != nil {
		return nil, err
	}
	if err := st.SetPos(len(rc.editedIDs)); err != nil {
		return nil, err
	}
	return st, nil
}

func compareKVAllStrict(a, b *qwen35.State, cfg *qwen35.Config, positions int) error {
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	for _, layer := range cfg.FullAttentionLayers() {
		for pos := 0; pos < positions; pos++ {
			ka, err := readK(a, layer, pos, kvDim)
			if err != nil {
				return err
			}
			kb, err := readK(b, layer, pos, kvDim)
			if err != nil {
				return err
			}
			if !kvBitsEqual(ka, kb) {
				return fmt.Errorf("K bits differ layer %d pos %d", layer, pos)
			}
			va, err := readV(a, layer, pos, kvDim)
			if err != nil {
				return err
			}
			vb, err := readV(b, layer, pos, kvDim)
			if err != nil {
				return err
			}
			if !kvBitsEqual(va, vb) {
				return fmt.Errorf("V bits differ layer %d pos %d", layer, pos)
			}
		}
	}
	return nil
}

func makeFixture(tok interface {
	Encode(string) ([]int32, error)
	EOS() int32
}) (string, []int32, error) {
	return "", nil, nil
}

func (rc *runCtx) buildFixture() error {
	// Fixed neutral text; tokenizer is the Go tokenizer from the same GGUF.
	text := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 24)
	ids, err := rc.loaded.Tokenizer.Encode(text)
	if err != nil {
		return fmt.Errorf("encode fixture text: %w", err)
	}
	if len(ids) < 88 {
		return fmt.Errorf("fixture text encodes to %d tokens, need 88", len(ids))
	}
	ids = append([]int32(nil), ids[:88]...)
	for i, id := range ids {
		if id < 0 || int(id) >= rc.cfg.VocabSize {
			return fmt.Errorf("fixture token %d at %d out of vocab", id, i)
		}
	}
	rc.P = append([]int32(nil), ids[:32]...)
	rc.X = append([]int32(nil), ids[32:48]...)
	rc.S = append([]int32(nil), ids[48:80]...)
	rc.Q = append([]int32(nil), ids[80:88]...)
	raw := make([]byte, len(ids)*4)
	for i, id := range ids {
		binary.LittleEndian.PutUint32(raw[i*4:], uint32(id))
	}
	tokenSHA := sha256.Sum256(raw)
	rc.fixtureInf = FixtureInfo{
		Text: text, TokenSHA256: hex.EncodeToString(tokenSHA[:]),
		P: 32, X: 16, S: 32, Q: 8,
		PrefixIDs: append([]int32(nil), rc.P...), RemovedIDs: append([]int32(nil), rc.X...),
		SuffixIDs: append([]int32(nil), rc.S...), QueryIDs: append([]int32(nil), rc.Q...),
	}
	lineObj := map[string]any{
		"case_id": "fixture-main", "task_id": "fixture-task", "split": "explore",
		"kind": "FIXTURE", "family": "selfcheck", "direction": "", "position": "fixture",
		"delta": len(rc.X), "d": len(rc.S),
		"prefix_ids": rc.P, "removed_ids": rc.X, "suffix_ids": rc.S, "query_ids": rc.Q,
	}
	raw, err = json.Marshal(lineObj)
	if err != nil {
		return err
	}
	c, err := harness.ParseCaseLine(raw)
	if err != nil {
		return err
	}
	if err := harness.ValidateCaseForModel(c, rc.cfg.VocabSize, rc.cfg.ContextLength, fixtureMaxNewTokens); err != nil {
		return err
	}
	rc.fixture = c
	rc.fixtureRaw = raw
	rc.oldIDs = c.OldIDs()
	rc.editedIDs = c.EditedIDs()
	rc.targetCap = len(rc.editedIDs) + len(rc.Q) + fixtureMaxNewTokens
	return nil
}

func (rc *runCtx) initSources() error {
	oldCap := len(rc.oldIDs)
	if oldCap < 1 {
		oldCap = 1
	}
	exactCap := len(rc.editedIDs)
	if exactCap < 1 {
		exactCap = 1
	}
	oldState, err := statekit.NewGroupState(rc.cfg, oldCap, rc.format)
	if err != nil {
		return err
	}
	if len(rc.oldIDs) > 0 {
		if _, err := rc.loaded.Model.Prefill(rc.oldIDs, oldState, false); err != nil {
			return fmt.Errorf("prefill old source: %w", err)
		}
	}
	if oldState.Pos != len(rc.oldIDs) {
		return fmt.Errorf("old source pos %d != %d", oldState.Pos, len(rc.oldIDs))
	}
	exactState, err := statekit.NewGroupState(rc.cfg, exactCap, rc.format)
	if err != nil {
		return err
	}
	if len(rc.editedIDs) > 0 {
		if _, err := rc.loaded.Model.Prefill(rc.editedIDs, exactState, false); err != nil {
			return fmt.Errorf("prefill exact source: %w", err)
		}
	}
	if exactState.Pos != len(rc.editedIDs) {
		return fmt.Errorf("exact source pos %d != %d", exactState.Pos, len(rc.editedIDs))
	}
	rc.oldState, rc.exactState = oldState, exactState
	rc.oldRaw = append([]byte(nil), oldState.Snapshot()...)
	rc.exactRaw = append([]byte(nil), exactState.Snapshot()...)
	if err := statekit.ParseSnapshot(rc.layout, rc.oldRaw); err != nil {
		return err
	}
	if err := statekit.ParseSnapshot(rc.layout, rc.exactRaw); err != nil {
		return err
	}
	rc.oldSHA = statekit.SnapshotSHA256(rc.oldRaw).SHA256
	rc.exactSHA = statekit.SnapshotSHA256(rc.exactRaw).SHA256
	rc.oldPos = oldState.Pos
	rc.exactPos = exactState.Pos
	return nil
}

func (rc *runCtx) sourceInvariant() error {
	if rc.oldState.Pos != rc.oldPos || rc.exactState.Pos != rc.exactPos {
		return fmt.Errorf("source pos changed")
	}
	if statekit.SnapshotSHA256(rc.oldRaw).SHA256 != rc.oldSHA || statekit.SnapshotSHA256(rc.exactRaw).SHA256 != rc.exactSHA {
		return fmt.Errorf("source snapshot hash changed")
	}
	oldNow := append([]byte(nil), rc.oldState.Snapshot()...)
	exactNow := append([]byte(nil), rc.exactState.Snapshot()...)
	if !bytes.Equal(oldNow, rc.oldRaw) || !bytes.Equal(exactNow, rc.exactRaw) {
		return fmt.Errorf("source snapshot bytes changed")
	}
	return nil
}

func (rc *runCtx) item4() (ItemResult, error) {
	start := time.Now()
	res := ItemResult{
		ID: 4, Name: "delta_rope_vs_native_rope", ThresholdKey: "T_rope,T_rope_f16",
		Controls: map[string]any{},
	}
	cal, err := runRopeCalibration(rc.cfg, []int64{41, 42})
	if err != nil {
		res.Raw = map[string]any{"error": err.Error()}
		res.Pass = false
		res.Notes = "rope calibration error"
		res.ElapsedS = time.Since(start).Seconds()
		return res, err
	}
	res.Raw = cal.Raw
	res.Pass = cal.Pass
	res.Controls = map[string]any{
		"negative_sign_rejected":    cal.Raw["negative_sign_rejected"],
		"negative_shuffle_rejected": cal.Raw["negative_shuffle_rejected"],
		"T_rope":                    cal.TRope,
		"T_rope_f16":                cal.TRopeF16,
	}
	res.Notes = "FP64 independent reference; seeds 41/42; real F16 KV row read/write; wrong-sign and shuffled-dim negative controls must be rejected"
	res.ElapsedS = time.Since(start).Seconds()
	return res, nil
}

func (rc *runCtx) item9() (ItemResult, NoiseEnvelope, map[string]any, error) {
	start := time.Now()
	res := ItemResult{
		ID: 9, Name: "quantization_noise_calibration", ThresholdKey: "noise_envelope",
		Controls: map[string]any{},
	}
	env := NoiseEnvelope{}
	cfg := rc.cfg
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	editedLen := len(rc.editedIDs)

	// (a) Restore three independent states from the same snapshot and probe Q.
	var aLogits [][]float32
	for i := 0; i < 3; i++ {
		st, err := rc.stateWithRec(false)
		if err != nil {
			return res, env, nil, err
		}
		probe, err := harness.ProbeQuestion(rc.loaded.Model, st, rc.Q)
		if err != nil {
			return res, env, nil, err
		}
		aLogits = append(aLogits, probe.FirstLogits)
	}
	aMax, err := maxAbsDiff(aLogits[0], aLogits[1])
	if err != nil {
		return res, env, nil, err
	}
	m2, err := maxAbsDiff(aLogits[0], aLogits[2])
	if err != nil {
		return res, env, nil, err
	}
	if m2 > aMax {
		aMax = m2
	}
	aBits := bitsEqual(aLogits[0], aLogits[1]) && bitsEqual(aLogits[0], aLogits[2])
	aKL1, err := safeKL(aLogits[0], aLogits[1])
	if err != nil {
		return res, env, nil, err
	}
	aKL2, err := safeKL(aLogits[0], aLogits[2])
	if err != nil {
		return res, env, nil, err
	}
	aKL := math.Max(aKL1, aKL2)
	aTop, _ := top1Of(aLogits[0])

	// (b) CloneState copy/re-encode vs native A.
	nativeA, err := rc.stateWithRec(false)
	if err != nil {
		return res, env, nil, err
	}
	cloneA, err := statekit.CloneState(nativeA, cfg, rc.targetCap, rc.format)
	if err != nil {
		return res, env, nil, err
	}
	probeNative, err := harness.ProbeQuestion(rc.loaded.Model, nativeA, rc.Q)
	if err != nil {
		return res, env, nil, err
	}
	probeClone, err := harness.ProbeQuestion(rc.loaded.Model, cloneA, rc.Q)
	if err != nil {
		return res, env, nil, err
	}
	bMax, err := maxAbsDiff(probeNative.FirstLogits, probeClone.FirstLogits)
	if err != nil {
		return res, env, nil, err
	}
	bBits := bitsEqual(probeNative.FirstLogits, probeClone.FirstLogits)
	bKL, err := safeKL(probeNative.FirstLogits, probeClone.FirstLogits)
	if err != nil {
		return res, env, nil, err
	}
	bTopNative, _ := top1Of(probeNative.FirstLogits)
	bTopClone, _ := top1Of(probeClone.FirstLogits)

	// (c) F32 vs F16 native prefills of the same tokens; excluded from the
	// same-path noise envelope and reported as format sensitivity.
	sensLogits := make(map[string][]float32, 2)
	sensTop := make(map[string]int32, 2)
	for _, fmtChoice := range []struct {
		name string
		fmt  qwen35.KVFormat
	}{{"f16", qwen35.KVF16}, {"f32", qwen35.KVF32}} {
		st, err := statekit.NewGroupState(cfg, rc.targetCap, fmtChoice.fmt)
		if err != nil {
			return res, env, nil, err
		}
		if _, err := rc.loaded.Model.Prefill(rc.editedIDs, st, false); err != nil {
			return res, env, nil, fmt.Errorf("native %s prefill: %w", fmtChoice.name, err)
		}
		probe, err := harness.ProbeQuestion(rc.loaded.Model, st, rc.Q)
		if err != nil {
			return res, env, nil, err
		}
		sensLogits[fmtChoice.name] = probe.FirstLogits
		t, err := top1Of(probe.FirstLogits)
		if err != nil {
			return res, env, nil, err
		}
		sensTop[fmtChoice.name] = t
	}
	sensMax, err := maxAbsDiff(sensLogits["f16"], sensLogits["f32"])
	if err != nil {
		return res, env, nil, err
	}
	sensKLF16ToF32, err := safeKL(sensLogits["f16"], sensLogits["f32"])
	if err != nil {
		return res, env, nil, err
	}
	sensKLF32ToF16, err := safeKL(sensLogits["f32"], sensLogits["f16"])
	if err != nil {
		return res, env, nil, err
	}
	sensBits := bitsEqual(sensLogits["f16"], sensLogits["f32"])

	// (d) Thread count comparison on fixed 8-token input.
	shortTokens := append([]int32(nil), rc.Q...)
	if len(shortTokens) != 8 {
		return res, env, nil, fmt.Errorf("fixture Q must have 8 tokens for thread control")
	}
	oldProcs := runtime.GOMAXPROCS(0)
	runtime.GOMAXPROCS(32)
	st32, err := statekit.NewGroupState(cfg, len(shortTokens), rc.format)
	if err != nil {
		runtime.GOMAXPROCS(oldProcs)
		return res, env, nil, err
	}
	lg32raw, err := rc.loaded.Model.Forward(shortTokens, st32)
	if err != nil {
		runtime.GOMAXPROCS(oldProcs)
		return res, env, nil, err
	}
	lg32 := append([]float32(nil), lg32raw...)
	runtime.GOMAXPROCS(1)
	st1, err := statekit.NewGroupState(cfg, len(shortTokens), rc.format)
	if err != nil {
		runtime.GOMAXPROCS(oldProcs)
		return res, env, nil, err
	}
	lg1raw, err := rc.loaded.Model.Forward(shortTokens, st1)
	if err != nil {
		runtime.GOMAXPROCS(oldProcs)
		return res, env, nil, err
	}
	lg1 := append([]float32(nil), lg1raw...)
	runtime.GOMAXPROCS(oldProcs)
	dMax, err := maxAbsDiff(lg32, lg1)
	if err != nil {
		return res, env, nil, err
	}
	dBits := bitsEqual(lg32, lg1)
	dKL, err := safeKL(lg32, lg1)
	if err != nil {
		return res, env, nil, err
	}
	dTop32, _ := top1Of(lg32)
	dTop1, _ := top1Of(lg1)

	env.LogitsMaxAbs = math.Max(aMax, math.Max(bMax, dMax))
	env.KL = math.Max(aKL, math.Max(bKL, dKL))
	samePathOK := aBits && bBits && dBits && aMax == 0 && bMax == 0 && dMax == 0 && aKL == 0 && bKL == 0 && dKL == 0
	topOK := aTop == bTopNative && bTopNative == bTopClone && dTop32 == dTop1
	pass := samePathOK && topOK && env.LogitsMaxAbs == 0 && env.KL == 0
	res.Pass = pass
	res.Raw = map[string]any{
		"a_restore_three": map[string]any{
			"restored_states": 3, "logits_max_abs": aMax, "kl": aKL, "identical_bits": aBits, "top1": aTop,
		},
		"b_clone_reencode": map[string]any{
			"logits_max_abs": bMax, "kl": bKL, "identical_bits": bBits,
			"top1_native": bTopNative, "top1_clone": bTopClone,
		},
		"c_format_sensitivity": map[string]any{
			"f32_vs_f16_logits_max_abs": sensMax,
			"f32_vs_f16_kl_f16_to_f32": sensKLF16ToF32,
			"f32_vs_f16_kl_f32_to_f16": sensKLF32ToF16,
			"identical_bits": sensBits,
			"top1_f16": sensTop["f16"], "top1_f32": sensTop["f32"], "top1_match": sensTop["f16"] == sensTop["f32"],
			"excluded_from_noise_envelope": true,
		},
		"d_threads": map[string]any{
			"max_abs": dMax, "kl": dKL, "identical_bits": dBits,
			"gomaxprocs_a": 32, "gomaxprocs_b": 1, "tokens": len(shortTokens),
			"top1_a": dTop32, "top1_b": dTop1,
		},
		"e_top1": map[string]any{
			"a_top1": aTop, "b_top1_native": bTopNative, "b_top1_clone": bTopClone,
			"d_top1_32": dTop32, "d_top1_1": dTop1,
		},
		"noise_envelope": env,
	}
	res.Controls = map[string]any{
		"same_path_deterministic": samePathOK,
		"top1_consistent":         topOK,
		"format_sensitivity_excluded_from_envelope": true,
	}
	res.Notes = "same-path diffs must be exactly zero; F32-vs-F16 sensitivity reported separately"
	if !pass {
		res.Notes = fmt.Sprintf("same-path determinism failed: aMax=%g bMax=%g dMax=%g aKL=%g bKL=%g dKL=%g", aMax, bMax, dMax, aKL, bKL, dKL)
	}
	res.ElapsedS = time.Since(start).Seconds()
	sens := res.Raw["c_format_sensitivity"]
	_ = kvDim
	_ = editedLen
	controls := map[string]any{"format_sensitivity": sens}
	return res, env, controls, nil
}

func (rc *runCtx) makeGroupGroups() (*statekit.FourGroups, error) {
	spec := statekit.KVRequestSpec{
		PLen: len(rc.P), Delta: len(rc.X), SLen: len(rc.S),
		QLen: len(rc.Q), MaxNewTokens: fixtureMaxNewTokens, Capacity: rc.targetCap,
	}
	return statekit.BuildFourGroups(rc.loaded.Model, rc.oldState, rc.exactState, rc.format, spec)
}

func (rc *runCtx) item1() (ItemResult, map[string]any, error) {
	start := time.Now()
	res := ItemResult{ID: 1, Name: "empty_deletion_control", ThresholdKey: "bitwise_zero", Controls: map[string]any{}}
	spec := statekit.KVRequestSpec{
		PLen: len(rc.P), Delta: 0, SLen: len(rc.S),
		QLen: len(rc.Q), MaxNewTokens: fixtureMaxNewTokens, Capacity: rc.targetCap,
	}
	groups, err := statekit.BuildFourGroups(rc.loaded.Model, rc.exactState, rc.exactState, rc.format, spec)
	if err != nil {
		return res, nil, err
	}
	if groups.Drop.Delta != 0 || groups.Drop.Rotated || groups.Drop.RotatedRows != 0 {
		return res, nil, fmt.Errorf("empty deletion drop stats invalid: %+v", groups.Drop)
	}
	editedLen := len(rc.editedIDs)
	for name, st := range map[string]*qwen35.State{"A": groups.A, "B": groups.B, "C": groups.C, "D": groups.D} {
		if err := compareKVAllStrict(st, rc.exactState, rc.cfg, editedLen); err != nil {
			return res, nil, fmt.Errorf("empty deletion %s KV mismatch: %w", name, err)
		}
	}
	logits := make(map[string][]float32, 4)
	tokens := make(map[string][]int32, 4)
	top1s := make(map[string]int32, 4)
	for _, g := range []string{"A", "B", "C", "D"} {
		st := map[string]*qwen35.State{"A": groups.A, "B": groups.B, "C": groups.C, "D": groups.D}[g]
		probe, err := harness.ProbeQuestion(rc.loaded.Model, st, rc.Q)
		if err != nil {
			return res, nil, err
		}
		logits[g] = probe.FirstLogits
		top, err := top1Of(probe.FirstLogits)
		if err != nil {
			return res, nil, err
		}
		top1s[g] = top
		gen, err := harness.GenerateGreedy(rc.loaded.Model, rc.loaded.Tokenizer, st, probe.FirstLogits, harness.GenOptions{MaxNewTokens: 1})
		if err != nil {
			return res, nil, err
		}
		tokens[g] = append([]int32(nil), gen.GeneratedIDs...)
	}
	pairwise := 0.0
	allBits := true
	for i, a := range []string{"A", "B", "C", "D"} {
		for _, b := range []string{"A", "B", "C", "D"}[i+1:] {
			d, err := maxAbsDiff(logits[a], logits[b])
			if err != nil {
				return res, nil, err
			}
			if d > pairwise {
				pairwise = d
			}
			if !bitsEqual(logits[a], logits[b]) {
				allBits = false
			}
		}
	}
	tokensEqual := true
	for _, g := range []string{"B", "C", "D"} {
		if len(tokens[g]) != len(tokens["A"]) || len(tokens[g]) == 0 || tokens[g][0] != tokens["A"][0] {
			tokensEqual = false
		}
		if top1s[g] != top1s["A"] {
			tokensEqual = false
		}
	}
	pass := groups.Drop.Delta == 0 && !groups.Drop.Rotated && groups.Drop.RotatedRows == 0 && pairwise == 0 && allBits && tokensEqual
	res.Pass = pass
	res.Raw = map[string]any{
		"drop_stats": groups.Drop, "kv_bitwise_equal": true, "max_pairwise_logit_diff": pairwise,
		"logits_bitwise_equal": allBits, "tokens_equal": tokensEqual,
		"top1": top1s, "first_tokens": tokens,
	}
	res.Controls = map[string]any{"delta_zero_no_rotation": groups.Drop.Delta == 0 && !groups.Drop.Rotated}
	res.Notes = "old=exact P+S; CopyDeletedKV delta=0 must copy all rows bitwise; four groups identical"
	res.ElapsedS = time.Since(start).Seconds()
	summary := map[string]any{"pass": pass, "logits_bitwise_equal": allBits, "tokens_equal": tokensEqual, "max_pairwise_logit_diff": pairwise}
	return res, summary, nil
}

func (rc *runCtx) item2() (ItemResult, error) {
	start := time.Now()
	res := ItemResult{ID: 2, Name: "contiguous_segmented_forward_and_snapshot_restore", ThresholdKey: "bitwise_zero", Controls: map[string]any{}}
	cfg := rc.cfg
	// (a) independent P+S state; clone; compare snapshot/KV/Pos and Q logits.
	base, err := statekit.NewGroupState(cfg, rc.targetCap, rc.format)
	if err != nil {
		return res, err
	}
	if _, err := rc.loaded.Model.Prefill(rc.editedIDs, base, false); err != nil {
		return res, err
	}
	baseSnap := append([]byte(nil), base.Snapshot()...)
	baseDigest, err := statekit.KVStateDigest(base, cfg)
	if err != nil {
		return res, err
	}
	clone, err := statekit.CloneState(base, cfg, rc.targetCap, rc.format)
	if err != nil {
		return res, err
	}
	cloneSnap := clone.Snapshot()
	snapEqual := bytes.Equal(baseSnap, cloneSnap)
	cloneDigest, err := statekit.KVStateDigest(clone, cfg)
	if err != nil {
		return res, err
	}
	digestEqual := baseDigest == cloneDigest
	probeBase, err := harness.ProbeQuestion(rc.loaded.Model, base, rc.Q)
	if err != nil {
		return res, err
	}
	probeClone, err := harness.ProbeQuestion(rc.loaded.Model, clone, rc.Q)
	if err != nil {
		return res, err
	}
	aMax, err := maxAbsDiff(probeBase.FirstLogits, probeClone.FirstLogits)
	if err != nil {
		return res, err
	}
	aBits := bitsEqual(probeBase.FirstLogits, probeClone.FirstLogits)
	// Negative contract checks.
	badRestore := clone.Restore(baseSnap[:len(baseSnap)-4])
	badSetPos := clone.SetPos(rc.targetCap + 1)
	negOK := badRestore != nil && badSetPos != nil
	// Restore input immutability check.
	input := append([]byte(nil), rc.exactRaw...)
	before := append([]byte(nil), input...)
	testInputState, err := rc.stateWithRec(false)
	if err != nil {
		return res, err
	}
	if err := testInputState.Restore(input); err != nil {
		return res, err
	}
	restoreInputOK := bytes.Equal(before, input)

	// (b) segmented prefix continuation equivalence.
	all := append(append([]int32(nil), rc.editedIDs...), rc.Q...)
	baseline, err := statekit.NewGroupState(cfg, rc.targetCap, rc.format)
	if err != nil {
		return res, err
	}
	baseLogitsRaw, err := rc.loaded.Model.Forward(all, baseline)
	if err != nil {
		return res, err
	}
	baselineLogits := append([]float32(nil), baseLogitsRaw...)

	prefixState, err := statekit.NewGroupState(cfg, rc.targetCap, rc.format)
	if err != nil {
		return res, err
	}
	if _, err := rc.loaded.Model.Prefill(rc.P, prefixState, false); err != nil {
		return res, err
	}
	prefixClone, err := statekit.CloneState(prefixState, cfg, rc.targetCap, rc.format)
	if err != nil {
		return res, err
	}
	suffixQ := append(append([]int32(nil), rc.S...), rc.Q...)
	sqRaw, err := rc.loaded.Model.Forward(suffixQ, prefixClone)
	if err != nil {
		return res, err
	}
	sqLogits := append([]float32(nil), sqRaw...)
	sqMax, err := maxAbsDiff(baselineLogits, sqLogits)
	if err != nil {
		return res, err
	}
	sqBits := bitsEqual(baselineLogits, sqLogits)
	sqTopBase, _ := top1Of(baselineLogits)
	sqTop, _ := top1Of(sqLogits)

	psState, err := statekit.NewGroupState(cfg, rc.targetCap, rc.format)
	if err != nil {
		return res, err
	}
	if _, err := rc.loaded.Model.Prefill(rc.editedIDs, psState, false); err != nil {
		return res, err
	}
	psClone, err := statekit.CloneState(psState, cfg, rc.targetCap, rc.format)
	if err != nil {
		return res, err
	}
	qqRaw, err := rc.loaded.Model.Forward(rc.Q, psClone)
	if err != nil {
		return res, err
	}
	qqLogits := append([]float32(nil), qqRaw...)
	qqMax, err := maxAbsDiff(baselineLogits, qqLogits)
	if err != nil {
		return res, err
	}
	qqBits := bitsEqual(baselineLogits, qqLogits)
	qqTop, _ := top1Of(qqLogits)

	pass := snapEqual && digestEqual && aMax == 0 && aBits && negOK && restoreInputOK &&
		sqMax == 0 && sqBits && qqMax == 0 && qqBits && sqTopBase == sqTop && sqTopBase == qqTop && base.Pos == clone.Pos
	res.Pass = pass
	res.Raw = map[string]any{
		"a_clone": map[string]any{
			"snapshot_equal": snapEqual, "kv_digest_equal": digestEqual, "pos_equal": base.Pos == clone.Pos,
			"logits_max_abs": aMax, "logits_bitwise_equal": aBits,
			"restore_wrong_length_rejected": badRestore != nil, "set_pos_out_of_range_rejected": badSetPos != nil,
			"restore_input_unchanged": restoreInputOK,
		},
		"b_segmented": map[string]any{
			"prefix_boundary_max_abs": sqMax, "prefix_boundary_bitwise": sqBits,
			"prefix_boundary_top1_a": sqTopBase, "prefix_boundary_top1_b": sqTop,
			"prefix_plus_suffix_boundary_max_abs": qqMax, "prefix_plus_suffix_boundary_bitwise": qqBits,
			"prefix_plus_suffix_top1": qqTop,
		},
	}
	res.Controls = map[string]any{
		"restore_wrong_length_rejected": badRestore != nil,
		"set_pos_out_of_range_rejected": badSetPos != nil,
		"restore_input_unchanged":       restoreInputOK,
	}
	res.Notes = "F16 and F32 each run this item separately; any nonzero diff or swallowed error is invalid"
	res.ElapsedS = time.Since(start).Seconds()
	return res, nil
}

func (rc *runCtx) item3(env NoiseEnvelope) (ItemResult, error) {
	start := time.Now()
	res := ItemResult{ID: 3, Name: "fixed_kv_perturb_cycle_state_observable", ThresholdKey: "noise_envelope", Controls: map[string]any{}}
	groups, err := rc.makeGroupGroups()
	if err != nil {
		return res, err
	}
	// Compare the edited-prefix KV before probing Q: probing Q writes new KV
	// rows whose content depends on each group's recurrent state.
	digA, err := statekit.KVStateDigest(groups.A, rc.cfg)
	if err != nil {
		return res, err
	}
	digC, err := statekit.KVStateDigest(groups.C, rc.cfg)
	if err != nil {
		return res, err
	}
	kvEqual := digA == digC
	probeA, err := harness.ProbeQuestion(rc.loaded.Model, groups.A, rc.Q)
	if err != nil {
		return res, err
	}
	probeC, err := harness.ProbeQuestion(rc.loaded.Model, groups.C, rc.Q)
	if err != nil {
		return res, err
	}
	maxAbs, err := maxAbsDiff(probeA.FirstLogits, probeC.FirstLogits)
	if err != nil {
		return res, err
	}
	klAC, err := safeKL(probeA.FirstLogits, probeC.FirstLogits)
	if err != nil {
		return res, err
	}
	recDiff := !bytes.Equal(rc.oldRaw, rc.exactRaw)
	// Repeat A/C probes from fresh copies to verify deterministic values.
	a2, err := rc.stateWithRec(false)
	if err != nil {
		return res, err
	}
	c2, err := rc.stateWithRec(true)
	if err != nil {
		return res, err
	}
	pA2, err := harness.ProbeQuestion(rc.loaded.Model, a2, rc.Q)
	if err != nil {
		return res, err
	}
	pC2, err := harness.ProbeQuestion(rc.loaded.Model, c2, rc.Q)
	if err != nil {
		return res, err
	}
	repeatOK := bitsEqual(probeA.FirstLogits, pA2.FirstLogits) && bitsEqual(probeC.FirstLogits, pC2.FirstLogits)
	topA, _ := top1Of(probeA.FirstLogits)
	topC, _ := top1Of(probeC.FirstLogits)
	pass := kvEqual && recDiff && maxAbs > env.LogitsMaxAbs && klAC > env.KL && repeatOK
	res.Pass = pass
	res.Raw = map[string]any{
		"kv_digest_equal_A_C": kvEqual, "old_vs_exact_snapshot_differ": recDiff,
		"logits_max_abs": maxAbs, "kl_A_C": klAC,
		"noise_envelope_logits": env.LogitsMaxAbs, "noise_envelope_kl": env.KL,
		"top1_A": topA, "top1_C": topC, "repeat_identical_bits": repeatOK,
	}
	res.Controls = map[string]any{"max_abs_gt_envelope": maxAbs > env.LogitsMaxAbs, "kl_gt_envelope": klAC > env.KL}
	res.Notes = "A/C share exact KV, differ only recurrent state; differences must exceed frozen noise envelope; unit tests cover single-head/conv perturbations"
	res.ElapsedS = time.Since(start).Seconds()
	return res, nil
}

func (rc *runCtx) item5() (ItemResult, error) {
	start := time.Now()
	res := ItemResult{ID: 5, Name: "non_rotating_dims_and_value_unchanged", ThresholdKey: "bitwise_zero", Controls: map[string]any{}}
	cfg := rc.cfg
	editLen := len(rc.editedIDs)
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	dst, err := statekit.NewGroupState(cfg, editLen, rc.format)
	if err != nil {
		return res, err
	}
	stats, err := statekit.CopyDeletedKV(dst, rc.oldState, cfg, len(rc.P), len(rc.X), len(rc.S))
	if err != nil {
		return res, err
	}
	mismatches := 0
	checkedPrefix := 0
	for _, layer := range cfg.FullAttentionLayers() {
		for i := 0; i < len(rc.P); i++ {
			sk, err := readK(rc.oldState, layer, i, kvDim)
			if err != nil {
				return res, err
			}
			dk, err := readK(dst, layer, i, kvDim)
			if err != nil {
				return res, err
			}
			sv, err := readV(rc.oldState, layer, i, kvDim)
			if err != nil {
				return res, err
			}
			dv, err := readV(dst, layer, i, kvDim)
			if err != nil {
				return res, err
			}
			if !kvBitsEqual(sk, dk) || !kvBitsEqual(sv, dv) {
				mismatches++
			}
			checkedPrefix++
		}
		for j := 0; j < len(rc.S); j++ {
			srcPos := len(rc.P) + len(rc.X) + j
			dstPos := len(rc.P) + j
			sv, err := readV(rc.oldState, layer, srcPos, kvDim)
			if err != nil {
				return res, err
			}
			dv, err := readV(dst, layer, dstPos, kvDim)
			if err != nil {
				return res, err
			}
			if !kvBitsEqual(sv, dv) {
				mismatches++
			}
			sk, err := readK(rc.oldState, layer, srcPos, kvDim)
			if err != nil {
				return res, err
			}
			dk, err := readK(dst, layer, dstPos, kvDim)
			if err != nil {
				return res, err
			}
			for h := 0; h < cfg.KVHeadCount; h++ {
				base := h * cfg.HeadDim
				for d := cfg.RoPEDim; d < cfg.HeadDim; d++ {
					if math.Float32bits(sk[base+d]) != math.Float32bits(dk[base+d]) {
						mismatches++
					}
				}
			}
		}
	}
	// delta=0 case: all rows/dims must be bitwise identical.
	dstZero, err := statekit.NewGroupState(cfg, editLen, rc.format)
	if err != nil {
		return res, err
	}
	statsZero, err := statekit.CopyDeletedKV(dstZero, rc.exactState, cfg, len(rc.P), 0, len(rc.S))
	if err != nil {
		return res, err
	}
	zeroMismatch := 0
	for _, layer := range cfg.FullAttentionLayers() {
		for pos := 0; pos < editLen; pos++ {
			sk, _ := readK(rc.exactState, layer, pos, kvDim)
			dk, _ := readK(dstZero, layer, pos, kvDim)
			sv, _ := readV(rc.exactState, layer, pos, kvDim)
			dv, _ := readV(dstZero, layer, pos, kvDim)
			if sk == nil || dk == nil || sv == nil || dv == nil || !kvBitsEqual(sk, dk) || !kvBitsEqual(sv, dv) {
				zeroMismatch++
			}
		}
	}
	pass := mismatches == 0 && zeroMismatch == 0 && stats.Rotated && stats.RotatedRows == stats.FullLayers*len(rc.S) &&
		stats.RotatedDims == cfg.RoPEDim && !statsZero.Rotated && statsZero.RotatedRows == 0
	res.Pass = pass
	res.Raw = map[string]any{
		"delta_gt_0": map[string]any{
			"mismatches": mismatches, "checked_prefix_rows": checkedPrefix,
			"rotated": stats.Rotated, "rotated_rows": stats.RotatedRows, "rotated_dims": stats.RotatedDims,
			"full_layers": stats.FullLayers, "suffix_len": len(rc.S),
		},
		"delta_zero": map[string]any{
			"mismatches": zeroMismatch, "rotated": statsZero.Rotated, "rotated_rows": statsZero.RotatedRows,
		},
	}
	res.Controls = map[string]any{"nonrotating_mismatches": mismatches, "delta_zero_mismatches": zeroMismatch}
	res.Notes = "prefix K/V, suffix V, and suffix K non-rotating dims must be bitwise equal; delta=0 all rows/dims bitwise equal"
	res.ElapsedS = time.Since(start).Seconds()
	return res, nil
}

func (rc *runCtx) item6(item1Pass bool, item1Summary map[string]any) (ItemResult, error) {
	start := time.Now()
	res := ItemResult{ID: 6, Name: "zero_distance_same_source_branch", ThresholdKey: "bitwise_zero", Controls: map[string]any{}}
	cfg := rc.cfg
	// (a) shares item 1's empty-deletion result.
	partA := item1Pass
	// (b) S=0: prefill P once; exact branch stays at P, old branch continues X and deletes it.
	baseExact, err := statekit.NewGroupState(cfg, rc.targetCap, rc.format)
	if err != nil {
		return res, err
	}
	if _, err := rc.loaded.Model.Prefill(rc.P, baseExact, false); err != nil {
		return res, err
	}
	oldBranch, err := statekit.CloneState(baseExact, cfg, len(rc.P)+len(rc.X), rc.format)
	if err != nil {
		return res, err
	}
	if _, err := rc.loaded.Model.Prefill(rc.X, oldBranch, false); err != nil {
		return res, err
	}
	if oldBranch.Pos != len(rc.P)+len(rc.X) || baseExact.Pos != len(rc.P) {
		return res, fmt.Errorf("zero-distance branch positions invalid: old=%d exact=%d", oldBranch.Pos, baseExact.Pos)
	}
	spec := statekit.KVRequestSpec{
		PLen: len(rc.P), Delta: len(rc.X), SLen: 0,
		QLen: len(rc.Q), MaxNewTokens: fixtureMaxNewTokens, Capacity: rc.targetCap,
	}
	// BuildFourGroups requires targetLen <= Capacity and source states; exact branch has Pos=P.
	if rc.targetCap < len(rc.P)+len(rc.Q)+fixtureMaxNewTokens {
		return res, fmt.Errorf("target capacity %d too small for zero-distance branch", rc.targetCap)
	}
	groups, err := statekit.BuildFourGroups(rc.loaded.Model, oldBranch, baseExact, rc.format, spec)
	if err != nil {
		return res, err
	}
	if groups.Drop.Rotated || groups.Drop.RotatedRows != 0 {
		return res, fmt.Errorf("zero-distance drop unexpectedly rotated")
	}
	// Source prefix K/V must be unchanged and A/C prefix equals exact; B/D equals old prefix.
	if err := compareKVAllStrict(groups.A, baseExact, cfg, len(rc.P)); err != nil {
		return res, fmt.Errorf("A/C prefix mismatch: %w", err)
	}
	if err := compareKVAllStrict(groups.A, oldBranch, cfg, len(rc.P)); err != nil {
		return res, fmt.Errorf("old branch prefix differs from exact prefix: %w", err)
	}
	if err := compareKVAllStrict(groups.B, oldBranch, cfg, len(rc.P)); err != nil {
		return res, fmt.Errorf("B/D prefix mismatch: %w", err)
	}
	logits := map[string][]float32{}
	tokens := map[string]int32{}
	positions := map[string]int{}
	for _, g := range []string{"A", "B", "C", "D"} {
		st := map[string]*qwen35.State{"A": groups.A, "B": groups.B, "C": groups.C, "D": groups.D}[g]
		probe, err := harness.ProbeQuestion(rc.loaded.Model, st, rc.Q)
		if err != nil {
			return res, err
		}
		logits[g] = probe.FirstLogits
		positions[g] = probe.QuestionStart
		top, err := top1Of(probe.FirstLogits)
		if err != nil {
			return res, err
		}
		tokens[g] = top
	}
	abMax, err := maxAbsDiff(logits["A"], logits["B"])
	if err != nil {
		return res, err
	}
	cdMax, err := maxAbsDiff(logits["C"], logits["D"])
	if err != nil {
		return res, err
	}
	abBits := bitsEqual(logits["A"], logits["B"])
	cdBits := bitsEqual(logits["C"], logits["D"])
	topOK := tokens["A"] == tokens["B"] && tokens["C"] == tokens["D"]
	posOK := true
	for _, g := range []string{"A", "B", "C", "D"} {
		if positions[g] != len(rc.P) {
			posOK = false
		}
	}
	pass := partA && abMax == 0 && cdMax == 0 && abBits && cdBits && topOK && posOK
	res.Pass = pass
	res.Raw = map[string]any{
		"a_empty_deletion": item1Summary,
		"b_zero_distance": map[string]any{
			"ab_logits_max_abs": abMax, "cd_logits_max_abs": cdMax,
			"ab_bitwise_equal": abBits, "cd_bitwise_equal": cdBits,
			"top1_A": tokens["A"], "top1_B": tokens["B"], "top1_C": tokens["C"], "top1_D": tokens["D"],
			"positions": positions, "rotated": groups.Drop.Rotated, "rotated_rows": groups.Drop.RotatedRows,
			"drop_stats": groups.Drop,
		},
	}
	res.Controls = map[string]any{"part_a_pass": partA, "ab_bits": abBits, "cd_bits": cdBits}
	res.Notes = "zero distance S=0 branch from single P prefill; A/B and C/D must be bitwise identical"
	res.ElapsedS = time.Since(start).Seconds()
	return res, nil
}

func (rc *runCtx) item7() (ItemResult, error) {
	start := time.Now()
	res := ItemResult{ID: 7, Name: "execution_order_swap_and_cache_isolation", ThresholdKey: "bitwise_zero", Controls: map[string]any{}}
	orders := [][]string{
		{"A", "B", "C", "D"},
		{"D", "C", "B", "A"},
		{"B", "A", "D", "C"},
	}
	type orderResult struct {
		logits map[string][]float32
		gens   map[string][]int32
		kls    map[string]float64
		top1s  map[string]int32
	}
	results := make([]orderResult, 0, len(orders))
	allDistinct := true
	for _, order := range orders {
		groups, err := rc.makeGroupGroups()
		if err != nil {
			return res, err
		}
		stateMap := map[string]*qwen35.State{"A": groups.A, "B": groups.B, "C": groups.C, "D": groups.D}
		if err := checkDistinct(stateMap); err != nil {
			allDistinct = false
			return res, err
		}
		or := orderResult{logits: map[string][]float32{}, gens: map[string][]int32{}, kls: map[string]float64{}, top1s: map[string]int32{}}
		for _, g := range order {
			st := stateMap[g]
			probe, err := harness.ProbeQuestion(rc.loaded.Model, st, rc.Q)
			if err != nil {
				return res, err
			}
			or.logits[g] = probe.FirstLogits
			top, err := top1Of(probe.FirstLogits)
			if err != nil {
				return res, err
			}
			or.top1s[g] = top
			gen, err := harness.GenerateGreedy(rc.loaded.Model, rc.loaded.Tokenizer, st, probe.FirstLogits, harness.GenOptions{MaxNewTokens: 2})
			if err != nil {
				return res, err
			}
			or.gens[g] = append([]int32(nil), gen.GeneratedIDs...)
		}
		cm, err := metrics.ComputeCaseMetrics(or.logits)
		if err != nil {
			return res, err
		}
		or.kls = map[string]float64{"A": cm.KLA, "B": cm.KLB, "C": cm.KLC, "D": cm.KLD}
		results = append(results, or)
	}
	// Compare per group across all orders.
	maxDiff := 0.0
	allBits := true
	allGens := true
	allKL := true
	allTop := true
	for _, g := range []string{"A", "B", "C", "D"} {
		for i := 1; i < len(results); i++ {
			d, err := maxAbsDiff(results[0].logits[g], results[i].logits[g])
			if err != nil {
				return res, err
			}
			if d > maxDiff {
				maxDiff = d
			}
			if !bitsEqual(results[0].logits[g], results[i].logits[g]) {
				allBits = false
			}
			if len(results[0].gens[g]) == 0 || len(results[0].gens[g]) != len(results[i].gens[g]) {
				allGens = false
			} else {
				for j := range results[0].gens[g] {
					if results[0].gens[g][j] != results[i].gens[g][j] {
						allGens = false
					}
				}
			}
			if math.Float64bits(results[0].kls[g]) != math.Float64bits(results[i].kls[g]) {
				allKL = false
			}
			if results[0].top1s[g] != results[i].top1s[g] {
				allTop = false
			}
		}
	}
	sourceOK := rc.sourceInvariant() == nil
	digOld, err := statekit.KVStateDigest(rc.oldState, rc.cfg)
	if err != nil {
		return res, err
	}
	digExact, err := statekit.KVStateDigest(rc.exactState, rc.cfg)
	if err != nil {
		return res, err
	}
	_ = digOld
	_ = digExact
	pass := allDistinct && maxDiff == 0 && allBits && allGens && allKL && allTop && sourceOK
	res.Pass = pass
	res.Raw = map[string]any{
		"orders": orders, "pool_table_distinct": allDistinct,
		"logits_max_abs": maxDiff, "logits_bitwise_equal": allBits,
		"generated_tokens_equal": allGens, "kl_equal": allKL, "top1_equal": allTop,
		"source_invariant": sourceOK,
		"sample1_gens": results[0].gens, "sample1_kls": results[0].kls,
	}
	res.Controls = map[string]any{"pool_table_distinct": allDistinct, "source_invariant": sourceOK}
	res.Notes = "three orders ABCD/DCBA/BADC; fresh independent states per order; source states never used for forward"
	res.ElapsedS = time.Since(start).Seconds()
	return res, nil
}

func checkDistinct(m map[string]*qwen35.State) error {
	states := make([]*qwen35.State, 0, len(m))
	for _, g := range []string{"A", "B", "C", "D"} {
		states = append(states, m[g])
	}
	for i := 0; i < len(states); i++ {
		if states[i] == nil {
			return fmt.Errorf("nil group state")
		}
		for j := i + 1; j < len(states); j++ {
			if states[i] == states[j] || states[i].Pool() == states[j].Pool() || states[i].Table() == states[j].Table() {
				return fmt.Errorf("group states share state/pool/table pointers")
			}
		}
	}
	return nil
}

func (rc *runCtx) item8() (ItemResult, error) {
	start := time.Now()
	res := ItemResult{ID: 8, Name: "repeated_execution_source_snapshot_immutable", ThresholdKey: "bitwise_zero", Controls: map[string]any{}}
	cfg := rc.cfg
	// Restore must not mutate its input buffer.
	input := append([]byte(nil), rc.exactRaw...)
	inputBefore := append([]byte(nil), input...)
	restoreTest, err := rc.stateWithRec(false)
	if err != nil {
		return res, err
	}
	if err := restoreTest.Restore(input); err != nil {
		return res, err
	}
	restoreInputOK := bytes.Equal(inputBefore, input)

	// Precompute expected state rows from immutable source snapshots.
	stateRows, err := statekit.HeadStatsRows(rc.fixture.CaseID, rc.fixture.TaskID, rc.fixture.Kind, rc.loaded.Info.Path, rc.formatName, len(rc.S), rc.layout, rc.oldRaw, rc.exactRaw)
	if err != nil {
		return res, err
	}
	beforeDigits := map[string]any{}
	digOldBefore, err := statekit.KVStateDigest(rc.oldState, cfg)
	if err != nil {
		return res, err
	}
	digExactBefore, err := statekit.KVStateDigest(rc.exactState, cfg)
	if err != nil {
		return res, err
	}
	beforeDigits["old"] = statekit.DigestHex(digOldBefore)
	beforeDigits["exact"] = statekit.DigestHex(digExactBefore)
	beforeSHA := map[string]string{"old": rc.oldSHA, "exact": rc.exactSHA}
	beforePos := map[string]int{"old": rc.oldPos, "exact": rc.exactPos}
	_ = beforeSHA
	_ = beforePos

	type roundResult struct {
		logits map[string][]float32
		gens   map[string][]int32
		kls    map[string]float64
		rows   []statekit.StateRow
	}
	runRound := func() (roundResult, error) {
		rr := roundResult{logits: map[string][]float32{}, gens: map[string][]int32{}, kls: map[string]float64{}}
		groups, err := rc.makeGroupGroups()
		if err != nil {
			return rr, err
		}
		stateMap := map[string]*qwen35.State{"A": groups.A, "B": groups.B, "C": groups.C, "D": groups.D}
		for _, g := range []string{"A", "B", "C", "D"} {
			st := stateMap[g]
			probe, err := harness.ProbeQuestion(rc.loaded.Model, st, rc.Q)
			if err != nil {
				return rr, err
			}
			rr.logits[g] = probe.FirstLogits
			gen, err := harness.GenerateGreedy(rc.loaded.Model, rc.loaded.Tokenizer, st, probe.FirstLogits, harness.GenOptions{MaxNewTokens: 2})
			if err != nil {
				return rr, err
			}
			rr.gens[g] = append([]int32(nil), gen.GeneratedIDs...)
		}
		cm, err := metrics.ComputeCaseMetrics(rr.logits)
		if err != nil {
			return rr, err
		}
		rr.kls = map[string]float64{"A": cm.KLA, "B": cm.KLB, "C": cm.KLC, "D": cm.KLD}
		rr.rows, err = statekit.HeadStatsRows(rc.fixture.CaseID, rc.fixture.TaskID, rc.fixture.Kind, rc.loaded.Info.Path, rc.formatName, len(rc.S), rc.layout, rc.oldRaw, rc.exactRaw)
		if err != nil {
			return rr, err
		}
		return rr, nil
	}
	r1, err := runRound()
	if err != nil {
		return res, err
	}
	sourceAfter1 := rc.sourceInvariant()
	r2, err := runRound()
	if err != nil {
		return res, err
	}
	sourceAfter2 := rc.sourceInvariant()
	digOldAfter, err := statekit.KVStateDigest(rc.oldState, cfg)
	if err != nil {
		return res, err
	}
	digExactAfter, err := statekit.KVStateDigest(rc.exactState, cfg)
	if err != nil {
		return res, err
	}
	sourceDigestSame := statekit.DigestHex(digOldAfter) == beforeDigits["old"] && statekit.DigestHex(digExactAfter) == beforeDigits["exact"]
	maxDiff := 0.0
	allBits := true
	allGens := true
	allKL := true
	for _, g := range []string{"A", "B", "C", "D"} {
		d, err := maxAbsDiff(r1.logits[g], r2.logits[g])
		if err != nil {
			return res, err
		}
		if d > maxDiff {
			maxDiff = d
		}
		if !bitsEqual(r1.logits[g], r2.logits[g]) {
			allBits = false
		}
		if len(r1.gens[g]) == 0 || len(r1.gens[g]) != len(r2.gens[g]) {
			allGens = false
		} else {
			for i := range r1.gens[g] {
				if r1.gens[g][i] != r2.gens[g][i] {
					allGens = false
				}
			}
		}
		if math.Float64bits(r1.kls[g]) != math.Float64bits(r2.kls[g]) {
			allKL = false
		}
	}
	rowsEqual := len(r1.rows) == len(r2.rows) && len(r1.rows) == len(stateRows)
	if rowsEqual {
		for i := range r1.rows {
			if r1.rows[i] != r2.rows[i] {
				rowsEqual = false
				break
			}
		}
	}
	sourceOK := sourceAfter1 == nil && sourceAfter2 == nil && sourceDigestSame &&
		statekit.SnapshotSHA256(rc.oldRaw).SHA256 == rc.oldSHA &&
		statekit.SnapshotSHA256(rc.exactRaw).SHA256 == rc.exactSHA &&
		statekit.SnapshotEqual(append([]byte(nil), rc.oldState.Snapshot()...), rc.oldRaw) &&
		statekit.SnapshotEqual(append([]byte(nil), rc.exactState.Snapshot()...), rc.exactRaw)
	// Confirm Restore did not mutate its input in BuildFourGroups path as well.
	pass := restoreInputOK && maxDiff == 0 && allBits && allGens && allKL && rowsEqual && sourceOK
	res.Pass = pass
	res.Raw = map[string]any{
		"rounds": 2,
		"logits_max_abs": maxDiff, "logits_bitwise_equal": allBits,
		"generated_tokens_equal": allGens, "kl_equal": allKL, "state_rows_equal": rowsEqual,
		"state_rows_count": len(stateRows),
		"source_snapshot_sha_equal": statekit.SnapshotSHA256(rc.oldRaw).SHA256 == rc.oldSHA && statekit.SnapshotSHA256(rc.exactRaw).SHA256 == rc.exactSHA,
		"source_kv_digest_equal":    sourceDigestSame,
		"source_pos_equal":          rc.oldState.Pos == rc.oldPos && rc.exactState.Pos == rc.exactPos,
		"source_invariant":          sourceOK, "restore_input_unchanged": restoreInputOK,
	}
	res.Controls = map[string]any{"restore_input_unchanged": restoreInputOK, "source_invariant": sourceOK}
	res.Notes = "two fresh four-group rounds from same source states; logits/tokens/KL/state rows bitwise identical; source snapshot/KV digest/Pos immutable"
	res.ElapsedS = time.Since(start).Seconds()
	return res, nil
}

func (rc *runCtx) item10() (ItemResult, error) {
	start := time.Now()
	res := ItemResult{ID: 10, Name: "artifact_readback_and_independent_recompute", ThresholdKey: "recompute_atol", Controls: map[string]any{}}
	parent := rc.opts.OutDir
	fixtureDir := filepath.Join(parent, "fixture")
	if err := os.Mkdir(fixtureDir, 0755); err != nil {
		return res, fmt.Errorf("create fixture output dir: %w", err)
	}
	startedFixture := harness.TimestampNow()
	outcome, err := harness.ExecuteCase(rc.loaded, rc.fixture, harness.CaseExecOptions{
		Mode: "generate", MaxNewTokens: fixtureMaxNewTokens, KVFormat: rc.format,
		StateStats: true, ModelName: rc.loaded.Info.Path,
	})
	if err != nil {
		return res, err
	}
	fixtureElapsed := outcome.Pair.ElapsedS
	limit := rc.opts.MaxWallSeconds
	estimate := harness.PrefillSeconds(len(rc.oldIDs)) + harness.PrefillSeconds(len(rc.editedIDs)) +
		4*harness.IncrementSeconds(len(rc.editedIDs), len(rc.Q)) +
		4*harness.IncrementSeconds(len(rc.editedIDs)+len(rc.Q), fixtureMaxNewTokens-1)
	budget := harness.NewBudget(limit, estimate, fixtureElapsed, float64(len(rc.oldIDs)+len(rc.editedIDs)+4*len(rc.Q)), float64(4*(fixtureMaxNewTokens-1)))
	if budget.Fits == false {
		// Still write fixture output; budget status blocked.
	}
	rawSum := sha256.Sum256(rc.fixtureRaw)
	status, err := harness.WriteRunDir(harness.RunOutputOptions{
		OutDir: fixtureDir, Stage: "fixture", RunID: rc.opts.RunID,
		CreatedUTC: startedFixture, StartedUTC: startedFixture, EndedUTC: harness.TimestampNow(),
		Loaded: rc.loaded, Cases: []harness.Case{rc.fixture},
		CasesSource: harness.CaseSet{Path: "fixture", SHA256: hex.EncodeToString(rawSum[:]), Cases: []harness.Case{rc.fixture}},
		Outcomes: []*harness.CaseOutcome{outcome}, CLIArgs: []string{"selfcheck-fixture"},
		Seed: rc.opts.Seed, KVFormat: rc.formatName, MaxNewTokens: fixtureMaxNewTokens,
		Mode: "generate", StateStats: true, SharePrefix: false, Thresholds: nil,
		Budget: budget, SourceSHA: rc.opts.SourceSHA, Status: "pass",
		ExtraChecks: map[string]bool{"fixture_stage": true},
	})
	if err != nil {
		return res, err
	}
	fixturePass := status.Status == "pass"
	verifyResultPath := filepath.Join(parent, "verify-fixture.json")
	exePath := rc.opts.ExePath
	if exePath == "" {
		exePath, err = os.Executable()
		if err != nil {
			return res, err
		}
	}
	cmd := exec.Command(exePath, "verify", "--out", fixtureDir, "--model", rc.opts.ModelPath,
		"--recompute-atol", fmt.Sprintf("%g", RecomputeAtol), "--replay-case-count", "1",
		"--result-out", verifyResultPath)
	cmd.Env = os.Environ()
	output, runErr := cmd.CombinedOutput()
	verifyExit := 0
	if runErr != nil {
		if ee, ok := runErr.(*exec.ExitError); ok {
			verifyExit = ee.ExitCode()
		} else {
			verifyExit = -1
		}
	}
	verifyPass := false
	verifyStatus := ""
	mismatches := 0
	if data, err := os.ReadFile(verifyResultPath); err == nil {
		var parsed struct {
			Status     string `json:"status"`
			Mismatches []any  `json:"mismatches"`
		}
		if err := json.Unmarshal(data, &parsed); err == nil {
			verifyStatus = parsed.Status
			mismatches = len(parsed.Mismatches)
			if parsed.Status == "pass" && len(parsed.Mismatches) == 0 {
				verifyPass = true
			}
		}
	}
	pass := fixturePass && verifyExit == 0 && verifyPass && mismatches == 0
	res.Pass = pass
	res.Raw = map[string]any{
		"fixture_dir": "fixture", "fixture_status": status.Status,
		"verify_exit_code": verifyExit, "verify_status": verifyStatus,
		"verify_mismatch_count": mismatches, "verify_result": "verify-fixture.json",
		"verify_stdout": string(output), "recompute_atol": RecomputeAtol,
		"verify_replay_case_count": 1,
	}
	res.Controls = map[string]any{"fixture_status_pass": fixturePass, "verify_exit_zero": verifyExit == 0}
	res.Notes = "fixture written first; independent subprocess verify uses --recompute-atol and --replay-case-count 1; thresholds not yet published"
	res.ElapsedS = time.Since(start).Seconds()
	return res, nil
}

func writeSelfcheckStatus(outDir, statusStr, errorClass string, failures []string, startedUTC, endedUTC string, items []ItemResult, fixture FixtureInfo, checks map[string]bool) error {
	if failures == nil {
		failures = []string{}
	}
	artifacts, err := harnessArtifacts(outDir, map[string]bool{"status.json": true})
	if err != nil {
		return err
	}
	status := map[string]any{
		"status":                        statusStr,
		"pending_independent_acceptance": statusStr == "pass",
		"checks":                        checks,
		"counts": map[string]any{
			"items": len(items),
		},
		"failures":    failures,
		"artifacts":   artifacts,
		"error_class": errorClass,
		"started_utc": startedUTC,
		"ended_utc":   endedUTC,
	}
	return harness.WriteJSONAtomic(filepath.Join(outDir, "status.json"), status)
}

func harnessArtifacts(root string, exclude map[string]bool) (map[string]string, error) {
	out := map[string]string{}
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		if exclude[rel] {
			return nil
		}
		h, err := harness.HashFile(path)
		if err != nil {
			return err
		}
		out[rel] = h
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func collectThresholds(rc *runCtx, items map[int]ItemResult, env NoiseEnvelope, sens map[string]any, createdUTC string) ThresholdsFile {
	item4 := items[4]
	item9 := items[9]
	neg := map[string]bool{}
	if v, ok := item4.Raw["negative_sign_rejected"].(bool); ok {
		neg["negative_sign_rejected"] = v
	}
	if v, ok := item4.Raw["negative_shuffle_rejected"].(bool); ok {
		neg["negative_shuffle_rejected"] = v
	}
	if v, ok := item9.Controls["same_path_deterministic"].(bool); ok {
		neg["same_path_deterministic"] = v
	}
	if v, ok := item9.Controls["top1_consistent"].(bool); ok {
		neg["top1_consistent"] = v
	}
	ids := make([]int, 0, len(items))
	passMap := map[string]bool{}
	allPass := len(items) == 10
	for id := 1; id <= 10; id++ {
		it, ok := items[id]
		if !ok {
			allPass = false
			continue
		}
		ids = append(ids, id)
		passMap[fmt.Sprintf("%d", id)] = it.Pass
		if !it.Pass {
			allPass = false
		}
	}
	return ThresholdsFile{
		SchemaVersion:       "r1-1a-thresholds-v1",
		ModelSHA256:         rc.loaded.Info.SHA256,
		YuukaCommit:         rc.loaded.Info.YuukaCommit,
		KVFormat:            rc.formatName,
		PrimaryFormatChoice: "f16",
		NoaSourceSHA256:     rc.opts.SourceSHA,
		Seed:                rc.opts.Seed,
		CreatedUTC:          createdUTC,
		FixtureTokenSHA256:  rc.fixtureInf.TokenSHA256,
		SelfcheckPass:       allPass,
		SelfcheckItemIDs:    ids,
		SelfcheckItemPass:   passMap,
		NoiseEnvelope:       env,
		TRope:               TRopeLimit(),
		TRopeF16:            TRopeF16Limit(),
		RecomputeAtol:       RecomputeAtol,
		NegativeControls:    neg,
		Controls: map[string]any{
			"item4":            item4.Raw,
			"item9":            item9.Raw,
			"format_sensitivity": sens,
		},
	}
}

// Run executes all ten selfcheck items and writes parent artifacts only after
// every item (including independent fixture verify/replay) has passed.
func Run(opts Options) error {
	startedUTC := harness.TimestampNow()
	start := time.Now()
	if opts.OutDir == "" || opts.ModelPath == "" {
		return fmt.Errorf("%w: model path and out dir required", modelio.ErrInvalidArgs)
	}
	if opts.FormatName == "" {
		opts.FormatName = strings.ToLower(opts.KVFormat.String())
	}
	if opts.KVFormat != qwen35.KVF16 && opts.KVFormat != qwen35.KVF32 {
		return fmt.Errorf("%w: selfcheck supports f16/f32 only", modelio.ErrInvalidArgs)
	}
	if opts.MaxWallSeconds <= 0 {
		opts.MaxWallSeconds = 3600
	}
	if opts.Seed == 0 {
		opts.Seed = 42
	}
	items := make(map[int]ItemResult)
	failures := []string{}
	failed := func(errClass string, err error) error {
		if err != nil {
			failures = append(failures, err.Error())
		}
		ordered := make([]ItemResult, 0, len(items))
		for id := 1; id <= 10; id++ {
			if it, ok := items[id]; ok {
				ordered = append(ordered, it)
			}
		}
		_ = ordered
		return err
	}
	if Estimate := harness.EstimateSelfcheckSeconds(); Estimate > opts.MaxWallSeconds {
		failures = append(failures, fmt.Sprintf("estimated selfcheck %.1fs exceeds max wall %.1fs", Estimate, opts.MaxWallSeconds))
		_ = writeSelfcheckStatus(opts.OutDir, "blocked", "blocked", failures, startedUTC, harness.TimestampNow(), nil, FixtureInfo{}, map[string]bool{"budget_fits": false})
		return fmt.Errorf("%w: selfcheck estimate exceeds wall limit", modelio.ErrBlocked)
	}
	loaded, err := modelio.LoadModel(opts.ModelPath)
	if err != nil {
		_ = writeSelfcheckStatus(opts.OutDir, "blocked", "blocked", []string{err.Error()}, startedUTC, harness.TimestampNow(), nil, FixtureInfo{}, map[string]bool{"model_loaded": false})
		return err
	}
	defer loaded.Close()
	layout, err := modelio.BuildSnapshotLayout(loaded.Model.Config)
	if err != nil {
		return failed("invalid", err)
	}
	rc := &runCtx{opts: opts, loaded: loaded, cfg: loaded.Model.Config, layout: layout, format: opts.KVFormat, formatName: opts.FormatName}
	if err := rc.buildFixture(); err != nil {
		return failed("invalid", err)
	}
	// #4 is pure math/control and must run before model-dependent results are interpreted.
	it4, err := rc.item4()
	items[4] = it4
	if err != nil || !it4.Pass {
		failures = append(failures, "#4 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item4": false})
		return fmt.Errorf("%w: selfcheck #4 failed: %v", modelio.ErrInvalid, err)
	}
	if err := rc.initSources(); err != nil {
		return failed("invalid", err)
	}
	it9, env, sensControls, err := rc.item9()
	items[9] = it9
	if err != nil || !it9.Pass {
		failures = append(failures, "#9 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item9": false})
		return fmt.Errorf("%w: selfcheck #9 failed: %v", modelio.ErrInvalid, err)
	}
	sens, _ := sensControls["format_sensitivity"].(map[string]any)
	it1, sum1, err := rc.item1()
	items[1] = it1
	if err != nil || !it1.Pass {
		failures = append(failures, "#1 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item1": false})
		return fmt.Errorf("%w: selfcheck #1 failed: %v", modelio.ErrInvalid, err)
	}
	it2, err := rc.item2()
	items[2] = it2
	if err != nil || !it2.Pass {
		failures = append(failures, "#2 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item2": false})
		return fmt.Errorf("%w: selfcheck #2 failed: %v", modelio.ErrInvalid, err)
	}
	it3, err := rc.item3(env)
	items[3] = it3
	if err != nil || !it3.Pass {
		failures = append(failures, "#3 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item3": false})
		return fmt.Errorf("%w: selfcheck #3 failed: %v", modelio.ErrInvalid, err)
	}
	it5, err := rc.item5()
	items[5] = it5
	if err != nil || !it5.Pass {
		failures = append(failures, "#5 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item5": false})
		return fmt.Errorf("%w: selfcheck #5 failed: %v", modelio.ErrInvalid, err)
	}
	it6, err := rc.item6(it1.Pass, sum1)
	items[6] = it6
	if err != nil || !it6.Pass {
		failures = append(failures, "#6 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item6": false})
		return fmt.Errorf("%w: selfcheck #6 failed: %v", modelio.ErrInvalid, err)
	}
	if time.Since(start).Seconds() > opts.MaxWallSeconds {
		failures = append(failures, "wall limit exceeded before item 7")
		_ = writeSelfcheckStatus(opts.OutDir, "blocked", "blocked", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"budget_fits": false})
		return fmt.Errorf("%w: selfcheck wall limit exceeded", modelio.ErrBlocked)
	}
	it7, err := rc.item7()
	items[7] = it7
	if err != nil || !it7.Pass {
		failures = append(failures, "#7 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item7": false})
		return fmt.Errorf("%w: selfcheck #7 failed: %v", modelio.ErrInvalid, err)
	}
	it8, err := rc.item8()
	items[8] = it8
	if err != nil || !it8.Pass {
		failures = append(failures, "#8 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item8": false})
		return fmt.Errorf("%w: selfcheck #8 failed: %v", modelio.ErrInvalid, err)
	}
	if time.Since(start).Seconds() > opts.MaxWallSeconds {
		failures = append(failures, "wall limit exceeded before item 10")
		_ = writeSelfcheckStatus(opts.OutDir, "blocked", "blocked", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"budget_fits": false})
		return fmt.Errorf("%w: selfcheck wall limit exceeded", modelio.ErrBlocked)
	}
	it10, err := rc.item10()
	items[10] = it10
	if err != nil || !it10.Pass {
		failures = append(failures, "#10 failed")
		_ = writeSelfcheckStatus(opts.OutDir, "invalid", "invalid", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"item10": false})
		return fmt.Errorf("%w: selfcheck #10 failed: %v", modelio.ErrInvalid, err)
	}
	if time.Since(start).Seconds() > opts.MaxWallSeconds {
		failures = append(failures, "wall limit exceeded at final publish")
		_ = writeSelfcheckStatus(opts.OutDir, "blocked", "blocked", failures, startedUTC, harness.TimestampNow(), itemsSlice(items), rc.fixtureInf, map[string]bool{"budget_fits": false})
		return fmt.Errorf("%w: selfcheck wall limit exceeded at final publish", modelio.ErrBlocked)
	}
	// All ten items pass: publish thresholds, selfcheck.json, fixture hashes,
	// manifest and atomic parent status.
	endedUTC := harness.TimestampNow()
	thresholds := collectThresholds(rc, items, env, sens, endedUTC)
	thresholdsPath := filepath.Join(opts.OutDir, "thresholds.json")
	if err := harness.WriteJSONAtomic(thresholdsPath, thresholds); err != nil {
		return failed("invalid", err)
	}
	thresholdSHA, err := harness.HashFile(thresholdsPath)
	if err != nil {
		return failed("invalid", err)
	}
	orderedItems := itemsSlice(items)
	scFile := SelfcheckFile{
		SchemaVersion: "r1-1a-selfcheck-v1", RunID: opts.RunID, ModelPath: opts.ModelPath,
		ModelSHA256: loaded.Info.SHA256, KVFormat: rc.formatName, Seed: opts.Seed,
		CreatedUTC: endedUTC, Fixture: rc.fixtureInf, Items: orderedItems, AllPass: true,
	}
	if err := harness.WriteJSONAtomic(filepath.Join(opts.OutDir, "selfcheck.json"), scFile); err != nil {
		return failed("invalid", err)
	}
	// Parent manifest.
	info := loaded.Info
	rawCaseSum := sha256.Sum256(rc.fixtureRaw)
	manifest := harness.Manifest{
		SchemaVersion: "r1-1a-v1", Stage: "selfcheck", RunID: opts.RunID, CreatedUTC: endedUTC,
		YuukaCommit: info.YuukaCommit, NoaSourceSHA256: opts.SourceSHA,
		CLIArgs: append([]string(nil), opts.CLIArgs...), Seed: opts.Seed,
		KVFormat: rc.formatName, MaxNewTokens: fixtureMaxNewTokens, Mode: "selfcheck",
		StateStats: true, SharePrefix: false,
		Thresholds: &harness.ThresholdRef{Path: "thresholds.json", SHA256: thresholdSHA},
		Budget: harness.NewBudget(opts.MaxWallSeconds, harness.EstimateSelfcheckSeconds(), time.Since(start).Seconds(), 0, 0),
		Environment: harness.EnvInfo(),
		Model: harness.ModelManifest{
			Path: info.Path, SHA256: info.SHA256, Architecture: info.Architecture,
			Quantization: info.Quantization, Config: info.Config,
			FullLayers: append([]int(nil), info.FullLayers...),
			RecurrentLayers: append([]int(nil), info.RecurrentLayers...),
			VocabSize: info.VocabSize,
		},
		Tokenizer: harness.TokenizerManifest{
			Model: info.TokenizerModel, Pre: info.TokenizerPre, Vocab: info.VocabSize,
			EOS: info.EOS, TemplateSHA256: info.TemplateSHA256,
		},
		Cases: harness.CasesManifest{
			Path: "fixture", SHA256: hex.EncodeToString(rawCaseSum[:]),
			CaseIDs: []string{rc.fixture.CaseID}, Count: 1,
		},
		ArtifactSHA256: map[string]string{},
	}
	parentArtifacts, err := harnessArtifacts(opts.OutDir, map[string]bool{"manifest.json": true, "status.json": true})
	if err != nil {
		return failed("invalid", err)
	}
	manifest.ArtifactSHA256 = parentArtifacts
	if err := harness.WriteJSONAtomic(filepath.Join(opts.OutDir, "manifest.json"), manifest); err != nil {
		return failed("invalid", err)
	}
	allChecks := map[string]bool{
		"all_10_items_pass":      true,
		"thresholds_published":   true,
		"fixture_verify_pass":    true,
		"artifact_hash_chain":    true,
		"recompute_atol_fixed":   true,
		"no_old_r0_threshold_used": true,
	}
	for id := 1; id <= 10; id++ {
		if !items[id].Pass {
			allChecks["all_10_items_pass"] = false
		}
	}
	if err := writeSelfcheckStatus(opts.OutDir, "pass", "", []string{}, startedUTC, harness.TimestampNow(), orderedItems, rc.fixtureInf, allChecks); err != nil {
		return failed("invalid", err)
	}
	return nil
}

func itemsSlice(m map[int]ItemResult) []ItemResult {
	ids := make([]int, 0, len(m))
	for id := range m {
		ids = append(ids, id)
	}
	sort.Ints(ids)
	out := make([]ItemResult, 0, len(ids))
	for _, id := range ids {
		out = append(out, m[id])
	}
	return out
}
