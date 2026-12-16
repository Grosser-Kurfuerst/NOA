package verify

import (
	"encoding/binary"
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/yuuka-ai/yuuka/backend/cpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// Independent replay implementation. This file intentionally duplicates the
// minimal state construction, KV drop, delta-RoPE and greedy loop instead of
// importing any NOA implementation package, so verification cannot be masked
// by a shared bug.

type replaySlot struct {
	layer, convOff, convLen, sOff, sLen int
}

type replayLayout struct {
	slots      []replaySlot
	elements   int
	bytes      int
	rank       int
	stateSize  int
	convLayers int
	gdnHeads   int
}

func buildReplayLayout(cfg *qwen35.Config) (replayLayout, error) {
	if cfg == nil {
		return replayLayout{}, fmt.Errorf("nil config")
	}
	if cfg.SSMInnerSize != cfg.SSMTimeStepRank*cfg.SSMStateSize || cfg.SSMConvKernel < 2 {
		return replayLayout{}, fmt.Errorf("invalid SSM geometry")
	}
	convLen := (cfg.SSMConvKernel - 1) * (2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)
	sLen := cfg.SSMInnerSize * cfg.SSMStateSize
	var l replayLayout
	off := 0
	for layer := 0; layer < cfg.BlockCount; layer++ {
		if !cfg.IsRecurrent(layer) {
			continue
		}
		l.slots = append(l.slots, replaySlot{layer: layer, convOff: off, convLen: convLen, sOff: off + convLen, sLen: sLen})
		off += convLen + sLen
	}
	if len(l.slots) == 0 {
		return replayLayout{}, fmt.Errorf("no recurrent layers")
	}
	l.elements = off
	l.bytes = off * 4
	l.rank = cfg.SSMTimeStepRank
	l.stateSize = cfg.SSMStateSize
	l.convLayers = len(l.slots)
	l.gdnHeads = l.convLayers * l.rank
	return l, nil
}

func replayCheckFinite(vals []float32) error {
	for i, v := range vals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("non-finite value at %d", i)
		}
	}
	return nil
}

func replayCopyExact(dst, src *qwen35.State, cfg *qwen35.Config, srcOff, dstOff, n int) error {
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	if src.Pool().Format() != dst.Pool().Format() || src.Pool().KVDim() != kvDim || dst.Pool().KVDim() != kvDim {
		return fmt.Errorf("KV format/dim mismatch")
	}
	k := make([]float32, kvDim)
	v := make([]float32, kvDim)
	for _, layer := range cfg.FullAttentionLayers() {
		for i := 0; i < n; i++ {
			if err := src.Pool().ReadK(layer, src.Table(), srcOff+i, k); err != nil {
				return err
			}
			if err := src.Pool().ReadV(layer, src.Table(), srcOff+i, v); err != nil {
				return err
			}
			if err := replayCheckFinite(k); err != nil {
				return err
			}
			if err := replayCheckFinite(v); err != nil {
				return err
			}
			if err := dst.Pool().WriteRow(layer, dst.Table(), dstOff+i, k, v); err != nil {
				return err
			}
		}
	}
	return nil
}

func replayApplyDeltaRoPE(keys []float32, cfg *qwen35.Config, delta int) error {
	if delta < 0 || len(keys) != cfg.KVHeadCount*cfg.HeadDim {
		return fmt.Errorf("invalid delta-RoPE arguments")
	}
	if cfg.RoPEDim <= 0 || cfg.RoPEDim%2 != 0 || cfg.RoPEDim > cfg.HeadDim {
		return fmt.Errorf("invalid RoPE dimension")
	}
	cpu.ApplyRoPE(keys, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, -delta, cfg.RoPEFreqBase)
	return replayCheckFinite(keys)
}

func replayCopyDeleted(dst, src *qwen35.State, cfg *qwen35.Config, pLen, delta, sLen int) error {
	if src.Pos != pLen+delta+sLen || dst.Pos != 0 {
		return fmt.Errorf("unexpected source/destination position")
	}
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	if src.Pool().Format() != dst.Pool().Format() || src.Pool().KVDim() != kvDim || dst.Pool().KVDim() != kvDim {
		return fmt.Errorf("KV format/dim mismatch")
	}
	k := make([]float32, kvDim)
	v := make([]float32, kvDim)
	copyRow := func(layer, sp, dp int, rotate bool) error {
		if err := src.Pool().ReadK(layer, src.Table(), sp, k); err != nil {
			return err
		}
		if err := src.Pool().ReadV(layer, src.Table(), sp, v); err != nil {
			return err
		}
		if err := replayCheckFinite(k); err != nil {
			return err
		}
		if err := replayCheckFinite(v); err != nil {
			return err
		}
		if rotate {
			if err := replayApplyDeltaRoPE(k, cfg, delta); err != nil {
				return err
			}
		}
		return dst.Pool().WriteRow(layer, dst.Table(), dp, k, v)
	}
	rotated := delta > 0 && sLen > 0
	for _, layer := range cfg.FullAttentionLayers() {
		for i := 0; i < pLen; i++ {
			if err := copyRow(layer, i, i, false); err != nil {
				return err
			}
		}
		for j := 0; j < sLen; j++ {
			if err := copyRow(layer, pLen+delta+j, pLen+j, rotated); err != nil {
				return err
			}
		}
	}
	return nil
}

func replayArgmax(logits []float32) int32 {
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return int32(best)
}

func replayStateStats(layout replayLayout, oldRaw, exactRaw []byte) (map[string][3]float64, error) {
	if len(oldRaw) != layout.bytes || len(exactRaw) != layout.bytes {
		return nil, fmt.Errorf("snapshot length mismatch")
	}
	out := map[string][3]float64{}
	relFrob := func(off, n int) (float64, float64, error) {
		var sd, se float64
		for i := 0; i < n; i++ {
			o := math.Float32frombits(binary.LittleEndian.Uint32(oldRaw[(off+i)*4:]))
			e := math.Float32frombits(binary.LittleEndian.Uint32(exactRaw[(off+i)*4:]))
			of, ef := float64(o), float64(e)
			if math.IsNaN(of) || math.IsInf(of, 0) || math.IsNaN(ef) || math.IsInf(ef, 0) {
				return 0, 0, fmt.Errorf("non-finite snapshot value")
			}
			d := of - ef
			sd += d * d
			se += ef * ef
		}
		num := math.Sqrt(sd)
		den := math.Sqrt(se)
		floor := den
		if floor < 1e-8 {
			floor = 1e-8
		}
		return num, den, nil
	}
	for _, slot := range layout.slots {
		cn, cd, err := relFrob(slot.convOff, slot.convLen)
		if err != nil {
			return nil, err
		}
		crel := cn / math.Max(cd, 1e-8)
		out[fmt.Sprintf("conv/%d/-1", slot.layer)] = [3]float64{cn, cd, crel}
		headSize := layout.stateSize * layout.stateSize
		for h := 0; h < layout.rank; h++ {
			n, d, err := relFrob(slot.sOff+h*headSize, headSize)
			if err != nil {
				return nil, err
			}
			rel := n / math.Max(d, 1e-8)
			out[fmt.Sprintf("gdn/%d/%d", slot.layer, h)] = [3]float64{n, d, rel}
		}
	}
	return out, nil
}

func loadStatesForReplay(outDir, format string) (map[string]map[string][3]float64, error) {
	path := filepath.Join(outDir, "states.csv")
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	records, err := r.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(records) == 0 {
		return nil, fmt.Errorf("empty states.csv")
	}
	out := map[string]map[string][3]float64{}
	for _, rec := range records[1:] {
		if len(rec) != len(stateColumns) {
			return nil, fmt.Errorf("invalid states.csv row")
		}
		m := map[string]string{}
		for i, h := range stateColumns {
			m[h] = rec[i]
		}
		layer, err := strconv.Atoi(m["layer"])
		if err != nil {
			return nil, err
		}
		head, err := strconv.Atoi(m["head"])
		if err != nil {
			return nil, err
		}
		num, err := strconv.ParseFloat(m["num"], 64)
		if err != nil {
			return nil, err
		}
		den, err := strconv.ParseFloat(m["den"], 64)
		if err != nil {
			return nil, err
		}
		rel, err := strconv.ParseFloat(m["rel"], 64)
		if err != nil {
			return nil, err
		}
		if out[m["case_id"]] == nil {
			out[m["case_id"]] = map[string][3]float64{}
		}
		out[m["case_id"]][fmt.Sprintf("%s/%d/%d", m["channel"], layer, head)] = [3]float64{num, den, rel}
	}
	return out, nil
}

func runReplay(opts Options, manifest vManifest, cases []vCase, groupByKey map[string]vGroup,
	pairedByCase map[string]map[string]string, logitsByCase map[string]map[string][]float32, atol float64) (map[string]any, []string) {
	info := map[string]any{"cases_replayed": 0, "case_ids": []string{}}
	var errs []string
	addErr := func(format string, args ...any) {
		errs = append(errs, fmt.Sprintf(format, args...))
	}
	reader, err := gguf.Open(opts.ModelPath)
	if err != nil {
		addErr("replay open model: %v", err)
		return info, errs
	}
	defer reader.Close()
	arch, err := reader.String("general.architecture")
	if err != nil {
		addErr("replay architecture: %v", err)
		return info, errs
	}
	if arch != qwen35.Architecture && arch != qwen35.MoEArchitecture {
		addErr("replay unsupported architecture %q", arch)
		return info, errs
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		addErr("replay tokenizer: %v", err)
		return info, errs
	}
	model, err := qwen35.Load(reader)
	if err != nil {
		addErr("replay load model: %v", err)
		return info, errs
	}
	if model.Config.Architecture != manifest.Model.Architecture ||
		model.Config.BlockCount != manifest.Model.Config.BlockCount ||
		model.Config.VocabSize != manifest.Model.Config.VocabSize ||
		model.Config.ContextLength != manifest.Model.Config.ContextLength ||
		model.Config.KVHeadCount != manifest.Model.Config.KVHeadCount ||
		model.Config.HeadDim != manifest.Model.Config.HeadDim ||
		model.Config.RoPEDim != manifest.Model.Config.RoPEDim ||
		model.Config.SSMTimeStepRank != manifest.Model.Config.SSMTimeStepRank ||
		model.Config.SSMStateSize != manifest.Model.Config.SSMStateSize ||
		model.Config.SSMConvKernel != manifest.Model.Config.SSMConvKernel ||
		model.Config.FullAttentionInterval != manifest.Model.Config.FullAttentionInterval {
		addErr("replay model config differs from manifest")
		return info, errs
	}
	if tok.VocabSize() != manifest.Tokenizer.Vocab || tok.EOSToken() != manifest.Tokenizer.EOS {
		addErr("replay tokenizer vocab/eos differs from manifest")
		return info, errs
	}
	var format qwen35.KVFormat
	switch strings.ToLower(manifest.KVFormat) {
	case "f16":
		format = qwen35.KVF16
	case "f32":
		format = qwen35.KVF32
	default:
		addErr("replay unsupported kv format %q", manifest.KVFormat)
		return info, errs
	}
	layout, err := buildReplayLayout(model.Config)
	if err != nil {
		addErr("replay layout: %v", err)
		return info, errs
	}
	var diskStates map[string]map[string][3]float64
	if manifest.StateStats {
		diskStates, err = loadStatesForReplay(opts.OutDir, manifest.KVFormat)
		if err != nil {
			addErr("replay read states.csv: %v", err)
			return info, errs
		}
	}
	n := opts.ReplayCaseCount
	if n > len(cases) {
		n = len(cases)
	}
	replayedIDs := make([]string, 0, n)
	logitsOK := true
	genOK := true
	statesOK := true
	for idx := 0; idx < n; idx++ {
		c := cases[idx]
		replayedIDs = append(replayedIDs, c.CaseID)
		mode := manifest.Mode
		if mode == "" || mode == "auto" {
			if c.Kind == "BEHAVIOR" || strings.HasPrefix(c.CaseID, "c-") {
				mode = "generate"
			} else {
				mode = "probe"
			}
		}
		pLen, delta, sLen, qLen := len(c.P), len(c.X), len(c.S), len(c.Q)
		oldLen := pLen + delta + sLen
		editedLen := pLen + sLen
		targetCap := editedLen + qLen + manifest.MaxNewTokens
		oldCap := oldLen
		if oldCap < 1 {
			oldCap = 1
		}
		exactCap := editedLen
		if exactCap < 1 {
			exactCap = 1
		}
		oldIDs := make([]int32, 0, oldLen)
		oldIDs = append(oldIDs, c.P...)
		oldIDs = append(oldIDs, c.X...)
		oldIDs = append(oldIDs, c.S...)
		editedIDs := make([]int32, 0, editedLen)
		editedIDs = append(editedIDs, c.P...)
		editedIDs = append(editedIDs, c.S...)
		oldState, err := qwen35.NewStateWithFormat(model.Config, oldCap, format)
		if err != nil {
			addErr("%s replay old state: %v", c.CaseID, err)
			continue
		}
		if _, err := model.Prefill(oldIDs, oldState, false); err != nil {
			addErr("%s replay prefill old: %v", c.CaseID, err)
			continue
		}
		exactState, err := qwen35.NewStateWithFormat(model.Config, exactCap, format)
		if err != nil {
			addErr("%s replay exact state: %v", c.CaseID, err)
			continue
		}
		if _, err := model.Prefill(editedIDs, exactState, false); err != nil {
			addErr("%s replay prefill exact: %v", c.CaseID, err)
			continue
		}
		oldRaw := append([]byte(nil), oldState.Snapshot()...)
		exactRaw := append([]byte(nil), exactState.Snapshot()...)
		if len(oldRaw) != layout.bytes || len(exactRaw) != layout.bytes {
			addErr("%s replay snapshot length mismatch", c.CaseID)
			continue
		}
		makeState := func(kvExact, recExact bool) (*qwen35.State, error) {
			st, err := qwen35.NewStateWithFormat(model.Config, targetCap, format)
			if err != nil {
				return nil, err
			}
			if kvExact {
				if err := replayCopyExact(st, exactState, model.Config, 0, 0, editedLen); err != nil {
					return nil, err
				}
			} else {
				if err := replayCopyDeleted(st, oldState, model.Config, pLen, delta, sLen); err != nil {
					return nil, err
				}
			}
			raw := exactRaw
			if !recExact {
				raw = oldRaw
			}
			cp := append([]byte(nil), raw...)
			if err := st.Restore(cp); err != nil {
				return nil, err
			}
			if err := st.SetPos(editedLen); err != nil {
				return nil, err
			}
			return st, nil
		}
		states := map[string]*qwen35.State{}
		for _, spec := range []struct {
			g              string
			kvExact, recEx bool
		}{{"A", true, true}, {"B", false, true}, {"C", true, false}, {"D", false, false}} {
			st, err := makeState(spec.kvExact, spec.recEx)
			if err != nil {
				addErr("%s replay build group %s: %v", c.CaseID, spec.g, err)
				continue
			}
			states[spec.g] = st
		}
		if len(states) != 4 {
			continue
		}
		// Replay logits/generation for all groups.
		for _, g := range []string{"A", "B", "C", "D"} {
			st := states[g]
			row, ok := groupByKey[c.CaseID+"/"+g]
			if !ok {
				addErr("%s replay missing group row %s", c.CaseID, g)
				continue
			}
			if st.Pos != editedLen {
				addErr("%s replay %s start pos %d != %d", c.CaseID, g, st.Pos, editedLen)
				continue
			}
			logitsRaw, err := model.Forward(c.Q, st)
			if err != nil {
				addErr("%s replay %s forward Q: %v", c.CaseID, g, err)
				continue
			}
			logits := append([]float32(nil), logitsRaw...)
			if st.Pos != editedLen+qLen {
				addErr("%s replay %s pos after Q %d != %d", c.CaseID, g, st.Pos, editedLen+qLen)
			}
			saved := logitsByCase[c.CaseID][g]
			if len(saved) != len(logits) {
				addErr("%s replay %s logits length mismatch", c.CaseID, g)
				logitsOK = false
			} else {
				bitEqual := true
				for i := range saved {
					if math.Float32bits(saved[i]) != math.Float32bits(logits[i]) {
						bitEqual = false
						break
					}
				}
				if !bitEqual {
					logitsOK = false
					addErr("%s replay %s first-step logits differ bitwise", c.CaseID, g)
				}
			}
			top := replayArgmax(logits)
			if row.FirstTokenID != top || row.PreferredTokenA != replayArgmax(logitsByCase[c.CaseID]["A"]) {
				addErr("%s replay %s first/preferred token mismatch", c.CaseID, g)
			}
			if row.QuestionStartPosition != editedLen || row.KVLenAfterProbe != editedLen+qLen || row.StatePosAfter != editedLen+qLen {
				addErr("%s replay %s position fields mismatch", c.CaseID, g)
			}
			if mode == "probe" {
				if row.Generated || row.GeneratedTokens != 0 || row.AnswerTokens != 0 || row.EOSHit || row.StopReason != "" || row.Text != "" {
					addErr("%s replay %s probe fields mismatch", c.CaseID, g)
					genOK = false
				}
				if row.FirstTokenID != top {
					addErr("%s replay %s probe first_token_id mismatch", c.CaseID, g)
				}
				continue
			}
			// Independent greedy generation from first logits.
			generated := make([]int32, 0, manifest.MaxNewTokens)
			current := append([]float32(nil), logits...)
			stopReason := ""
			eos := tok.EOSToken()
			for step := 0; step < manifest.MaxNewTokens; step++ {
				tid := replayArgmax(current)
				generated = append(generated, tid)
				if tid == eos {
					stopReason = "eos"
					break
				}
				if step == manifest.MaxNewTokens-1 {
					stopReason = "max_new_tokens"
					break
				}
				before := st.Pos
				nextRaw, err := model.Step(tid, st)
				if err != nil {
					addErr("%s replay %s generation step %d: %v", c.CaseID, g, step, err)
					genOK = false
					break
				}
				if st.Pos != before+1 {
					addErr("%s replay %s generation pos mismatch", c.CaseID, g)
					genOK = false
				}
				current = append(current[:0], nextRaw...)
				if err := replayCheckFinite(current); err != nil {
					addErr("%s replay %s generation logits: %v", c.CaseID, g, err)
					genOK = false
					break
				}
			}
			if stopReason == "" {
				genOK = false
				addErr("%s replay %s generation did not stop", c.CaseID, g)
				continue
			}
			eosHit := len(generated) > 0 && generated[len(generated)-1] == eos
			answer := generated
			if eosHit {
				answer = generated[:len(generated)-1]
			}
			text := ""
			if len(answer) > 0 {
				decoded, err := tok.Decode(answer)
				if err != nil {
					addErr("%s replay %s decode: %v", c.CaseID, g, err)
					genOK = false
				} else {
					text = decoded
				}
			}
			if row.StopReason != stopReason || row.EOSHit != eosHit ||
				row.GeneratedTokens != len(generated) || row.AnswerTokens != len(answer) ||
				row.Text != text || !int32SlicesEqual(row.GeneratedIDs, generated) ||
				!int32SlicesEqual(row.AnswerIDs, answer) ||
				row.FirstTokenID != generated[0] {
				genOK = false
				addErr("%s replay %s generation fields mismatch", c.CaseID, g)
			}
		}
		if manifest.StateStats {
			recomputed, err := replayStateStats(layout, oldRaw, exactRaw)
			if err != nil {
				addErr("%s replay state stats: %v", c.CaseID, err)
				statesOK = false
				continue
			}
			disk, ok := diskStates[c.CaseID]
			if !ok {
				addErr("%s replay no states.csv rows", c.CaseID)
				statesOK = false
				continue
			}
			if len(disk) != len(recomputed) {
				addErr("%s replay state row count %d != %d", c.CaseID, len(disk), len(recomputed))
				statesOK = false
			}
			for k, want := range recomputed {
				got, ok := disk[k]
				if !ok {
					addErr("%s replay state missing key %s", c.CaseID, k)
					statesOK = false
					continue
				}
				for j := 0; j < 3; j++ {
					if !approxEqual(got[j], want[j], atol) {
						addErr("%s replay state %s value mismatch", c.CaseID, k)
						statesOK = false
						break
					}
				}
			}
		}
	}
	info["cases_replayed"] = len(replayedIDs)
	info["case_ids"] = replayedIDs
	info["logits_bitwise_equal"] = logitsOK
	info["generation_equal"] = genOK
	info["state_rows_equal"] = statesOK
	info["atol"] = atol
	return info, errs
}

func int32SlicesEqual(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// expectedFixtureTokens independently reconstructs the fixed selfcheck
// fixture token sequence from the model tokenizer: the first 88 IDs of the
// fixed neutral sentence repeated 24 times (P=32, X=16, S=32, Q=8).
func expectedFixtureTokens(tok *tokenizer.Tokenizer) ([]int32, error) {
	if tok == nil {
		return nil, fmt.Errorf("nil tokenizer")
	}
	text := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 24)
	ids, err := tok.Encode(text)
	if err != nil {
		return nil, fmt.Errorf("encode fixture text: %w", err)
	}
	if len(ids) < 88 {
		return nil, fmt.Errorf("fixture text encodes to %d tokens, need 88", len(ids))
	}
	return append([]int32(nil), ids[:88]...), nil
}

// openTokenizerOnly loads only the tokenizer from the model GGUF for answer
// text verification when replay-case-count is 0 (no model weights loaded).
func openTokenizerOnly(modelPath string) (*tokenizer.Tokenizer, func() error, int, int32, error) {
	reader, err := gguf.Open(modelPath)
	if err != nil {
		return nil, nil, 0, 0, err
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		_ = reader.Close()
		return nil, nil, 0, 0, err
	}
	closeFn := func() error { return reader.Close() }
	return tok, closeFn, tok.VocabSize(), tok.EOSToken(), nil
}
