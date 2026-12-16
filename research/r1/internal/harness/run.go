package harness

import (
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/metrics"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/statekit"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

// ProbeResult is the first-step logits and position information after Q.
type ProbeResult struct {
	FirstLogits   []float32
	QuestionStart int
	KVLengthAfter int
	ProbeSeconds  float64
}

// ProbeQuestion feeds queryIDs tokenwise into st and returns a deep copy of
// the last-token logits before any subsequent forward overwrites scratch.
func ProbeQuestion(model *qwen35.Model, st *qwen35.State, queryIDs []int32) (ProbeResult, error) {
	var res ProbeResult
	if model == nil || model.Config == nil || st == nil {
		return res, fmt.Errorf("%w: nil model or state", modelio.ErrInvalid)
	}
	if len(queryIDs) == 0 {
		return res, fmt.Errorf("%w: empty query", modelio.ErrInvalid)
	}
	start := st.Pos
	if start < 0 || start+len(queryIDs) > st.Capacity {
		return res, fmt.Errorf("%w: query [%d,%d) exceeds capacity %d",
			modelio.ErrInvalid, start, start+len(queryIDs), st.Capacity)
	}
	for i, id := range queryIDs {
		if id < 0 || int(id) >= model.Config.VocabSize {
			return res, fmt.Errorf("%w: query token %d at %d out of vocab", modelio.ErrInvalid, id, i)
		}
	}
	t0 := time.Now()
	logits, err := model.Forward(queryIDs, st)
	if err != nil {
		return res, fmt.Errorf("%w: probe forward: %v", modelio.ErrInvalid, err)
	}
	elapsed := time.Since(t0).Seconds()
	if st.Pos != start+len(queryIDs) {
		return res, fmt.Errorf("%w: probe position %d != %d", modelio.ErrInvalid, st.Pos, start+len(queryIDs))
	}
	if len(logits) != model.Config.VocabSize {
		return res, fmt.Errorf("%w: first logits length %d != vocab %d", modelio.ErrInvalid, len(logits), model.Config.VocabSize)
	}
	copied := append([]float32(nil), logits...)
	if err := allFinite(copied); err != nil {
		return res, err
	}
	return ProbeResult{
		FirstLogits:   copied,
		QuestionStart: start,
		KVLengthAfter: st.Pos,
		ProbeSeconds:  elapsed,
	}, nil
}

// GroupRow is one line of groups.jsonl.
type GroupRow struct {
	CaseID                string  `json:"case_id"`
	TaskID                string  `json:"task_id"`
	Kind                  string  `json:"kind"`
	Group                 string  `json:"group"`
	Generated             bool    `json:"generated"`
	FirstTokenID          int32   `json:"first_token_id"`
	PreferredTokenA       int32   `json:"preferred_token_A"`
	Top1Mismatch          int     `json:"top1_mismatch"`
	KLAtoG                float64 `json:"kl_A_to_g"`
	KL                    float64 `json:"kl"`
	QuestionStartPosition int     `json:"question_start_position"`
	KVLenAfterProbe       int     `json:"kv_len_after_probe"`
	StatePosAfter         int     `json:"state_pos_after"`
	ProbeS                float64 `json:"probe_s"`
	RestoreS              float64 `json:"restore_s"`
	GenerateS             float64 `json:"generate_s"`
	GeneratedIDs          []int32 `json:"generated_ids"`
	AnswerIDs             []int32 `json:"answer_ids"`
	GeneratedTokens       int     `json:"generated_tokens"`
	AnswerTokens          int     `json:"answer_tokens"`
	EOSHit                bool    `json:"eos_hit"`
	StopReason            string  `json:"stop_reason"`
	Text                  string  `json:"text"`
	Mode                  string  `json:"mode"`
	Error                 string  `json:"error"`
}

// PairedRow is one line of paired.csv.
type PairedRow struct {
	TaskID                string  `json:"task_id"`
	CaseID                string  `json:"case_id"`
	Kind                  string  `json:"kind"`
	Delta                 int     `json:"delta"`
	D                     int     `json:"d"`
	Position              string  `json:"position"`
	Family                string  `json:"family"`
	Direction             string  `json:"direction"`
	Split                 string  `json:"split"`
	KLA                   float64 `json:"kl_A"`
	KLB                   float64 `json:"kl_B"`
	KLC                   float64 `json:"kl_C"`
	KLD                   float64 `json:"kl_D"`
	Top1A                 int     `json:"top1_A"`
	Top1B                 int     `json:"top1_B"`
	Top1C                 int     `json:"top1_C"`
	Top1D                 int     `json:"top1_D"`
	PreferredTokenA       int32   `json:"preferred_token_A"`
	PreferredTokenB       int32   `json:"preferred_token_B"`
	PreferredTokenC       int32   `json:"preferred_token_C"`
	PreferredTokenD       int32   `json:"preferred_token_D"`
	KVIncrement           float64 `json:"kv_increment"`
	RecIncrement          float64 `json:"rec_increment"`
	JointIncrement        float64 `json:"joint_increment"`
	MKV                   float64 `json:"M_KV"`
	MS                    float64 `json:"M_S"`
	Interaction           float64 `json:"interaction"`
	G                     float64 `json:"G"`
	KVRestoreDelta        float64 `json:"kv_restore_delta"`
	KLDToAdd              float64 `json:"kl_D_to_add"`
	KLAToAdd              float64 `json:"kl_A_to_add"`
	NegativeClamps        int     `json:"negative_clamps"`
	QuestionStartPosition int     `json:"question_start_position"`
	PrefillOldS           float64 `json:"prefill_old_s"`
	PrefillEditedS        float64 `json:"prefill_edited_s"`
	SnapshotOldS          float64 `json:"snapshot_old_s"`
	SnapshotEditedS       float64 `json:"snapshot_edited_s"`
	DropS                 float64 `json:"drop_s"`
	RestoreTotalS         float64 `json:"restore_total_s"`
	ProbeTotalS           float64 `json:"probe_total_s"`
	GenerateTotalS        float64 `json:"generate_total_s"`
	ElapsedS              float64 `json:"elapsed_s"`
	Error                 string  `json:"error"`
}

// CaseOutcome holds all rows and logits for one executed case.
type CaseOutcome struct {
	Case   Case
	Groups []GroupRow
	Pair   PairedRow
	States []statekit.StateRow
	Logits map[string][]float32
}

// CaseExecOptions controls one case execution.
type CaseExecOptions struct {
	Mode         string // probe|generate
	MaxNewTokens int
	KVFormat     qwen35.KVFormat
	StateStats   bool
	ModelName    string
	GroupOrder   []string // optional permutation; default A,B,C,D
}

type groupObs struct {
	group     string
	state     *qwen35.State
	probe     ProbeResult
	gen       *GenResult
	probeS    float64
	generateS float64
	restoreS  float64
}

// ExecuteCase runs one case's source prefills, four-group construction, Q
// probes, optional generation, metrics and state statistics.
func ExecuteCase(loaded *modelio.Loaded, c Case, opts CaseExecOptions) (*CaseOutcome, error) {
	caseStart := time.Now()
	if loaded == nil || loaded.Model == nil || loaded.Model.Config == nil || loaded.Tokenizer == nil {
		return nil, fmt.Errorf("%w: nil loaded model", modelio.ErrInvalid)
	}
	cfg := loaded.Model.Config
	if len(c.QueryIDs) == 0 {
		return nil, fmt.Errorf("%w: %s: empty query", modelio.ErrInvalid, c.CaseID)
	}
	resolved, err := c.ResolveMode(opts.Mode)
	if err != nil {
		return nil, err
	}
	if resolved != "probe" && resolved != "generate" {
		return nil, fmt.Errorf("%w: resolved mode %q", modelio.ErrInvalid, resolved)
	}
	if opts.MaxNewTokens < 1 {
		return nil, fmt.Errorf("%w: max_new_tokens must be >= 1", modelio.ErrInvalidArgs)
	}
	if opts.KVFormat != qwen35.KVF16 && opts.KVFormat != qwen35.KVF32 {
		return nil, fmt.Errorf("%w: unsupported KV format %s", modelio.ErrInvalidArgs, opts.KVFormat)
	}
	if err := ValidateCaseForModel(c, cfg.VocabSize, cfg.ContextLength, opts.MaxNewTokens); err != nil {
		return nil, err
	}
	pLen := len(c.PrefixIDs)
	delta := len(c.RemovedIDs)
	sLen := len(c.SuffixIDs)
	qLen := len(c.QueryIDs)
	oldLen := pLen + delta + sLen
	editedLen := pLen + sLen
	targetCap := editedLen + qLen + opts.MaxNewTokens
	if targetCap <= 0 || targetCap > cfg.ContextLength {
		return nil, fmt.Errorf("%w: %s: target capacity %d exceeds context %d",
			modelio.ErrBlocked, c.CaseID, targetCap, cfg.ContextLength)
	}
	oldCap := oldLen
	if oldCap < 1 {
		oldCap = 1
	}
	exactCap := editedLen
	if exactCap < 1 {
		exactCap = 1
	}
	oldIDs := c.OldIDs()
	editedIDs := c.EditedIDs()

	t0 := time.Now()
	oldState, err := statekit.NewGroupState(cfg, oldCap, opts.KVFormat)
	if err != nil {
		return nil, err
	}
	if len(oldIDs) > 0 {
		if _, err := loaded.Model.Prefill(oldIDs, oldState, false); err != nil {
			return nil, fmt.Errorf("%w: %s: prefill old: %v", modelio.ErrInvalid, c.CaseID, err)
		}
	}
	if oldState.Pos != oldLen {
		return nil, fmt.Errorf("%w: %s: old pos %d != %d", modelio.ErrInvalid, c.CaseID, oldState.Pos, oldLen)
	}
	prefillOldS := time.Since(t0).Seconds()

	t0 = time.Now()
	exactState, err := statekit.NewGroupState(cfg, exactCap, opts.KVFormat)
	if err != nil {
		return nil, err
	}
	if len(editedIDs) > 0 {
		if _, err := loaded.Model.Prefill(editedIDs, exactState, false); err != nil {
			return nil, fmt.Errorf("%w: %s: prefill edited: %v", modelio.ErrInvalid, c.CaseID, err)
		}
	}
	if exactState.Pos != editedLen {
		return nil, fmt.Errorf("%w: %s: exact pos %d != %d", modelio.ErrInvalid, c.CaseID, exactState.Pos, editedLen)
	}
	prefillEditedS := time.Since(t0).Seconds()

	// Capture independent source snapshot copies for state statistics and to
	// confirm BuildFourGroups observed the same immutable source.
	oldRaw := append([]byte(nil), oldState.Snapshot()...)
	if err := statekit.ParseSnapshot(loaded.Layout, oldRaw); err != nil {
		return nil, err
	}
	exactRaw := append([]byte(nil), exactState.Snapshot()...)
	if err := statekit.ParseSnapshot(loaded.Layout, exactRaw); err != nil {
		return nil, err
	}

	spec := statekit.KVRequestSpec{
		PLen: pLen, Delta: delta, SLen: sLen,
		QLen: qLen, MaxNewTokens: opts.MaxNewTokens,
		Capacity: targetCap,
	}
	tGroups := time.Now()
	groups, err := statekit.BuildFourGroups(loaded.Model, oldState, exactState, opts.KVFormat, spec)
	if err != nil {
		return nil, err
	}
	_ = time.Since(tGroups) // total construction is included in restore/drop timings
	if groups.OldRecSHA != statekit.SnapshotSHA256(oldRaw).SHA256 ||
		groups.ExactRecSHA != statekit.SnapshotSHA256(exactRaw).SHA256 {
		return nil, fmt.Errorf("%w: %s: snapshot hash mismatch during build", modelio.ErrSourceMutated, c.CaseID)
	}

	order := opts.GroupOrder
	if len(order) == 0 {
		order = []string{"A", "B", "C", "D"}
	}
	if len(order) != 4 {
		return nil, fmt.Errorf("%w: group order must have four entries", modelio.ErrInvalid)
	}
	stateByGroup := map[string]*qwen35.State{"A": groups.A, "B": groups.B, "C": groups.C, "D": groups.D}
	seenGroup := make(map[string]struct{}, 4)
	obs := make(map[string]*groupObs, 4)
	orderedObs := make([]*groupObs, 0, 4)
	logitsMap := make(map[string][]float32, 4)
	for _, g := range order {
		if g != "A" && g != "B" && g != "C" && g != "D" {
			return nil, fmt.Errorf("%w: invalid group %q", modelio.ErrInvalid, g)
		}
		if _, dup := seenGroup[g]; dup {
			return nil, fmt.Errorf("%w: duplicate group %q in order", modelio.ErrInvalid, g)
		}
		seenGroup[g] = struct{}{}
		st := stateByGroup[g]
		if st.Pos != editedLen {
			return nil, fmt.Errorf("%w: %s: %s pos %d != %d", modelio.ErrInvalid, c.CaseID, g, st.Pos, editedLen)
		}
		probe, err := ProbeQuestion(loaded.Model, st, c.QueryIDs)
		if err != nil {
			return nil, err
		}
		if probe.QuestionStart != editedLen {
			return nil, fmt.Errorf("%w: %s: %s question start %d != %d", modelio.ErrInvalid, c.CaseID, g, probe.QuestionStart, editedLen)
		}
		if probe.KVLengthAfter != editedLen+qLen {
			return nil, fmt.Errorf("%w: %s: %s kv length %d != %d", modelio.ErrInvalid, c.CaseID, g, probe.KVLengthAfter, editedLen+qLen)
		}
		o := &groupObs{
			group: g, state: st, probe: probe, probeS: probe.ProbeSeconds,
			restoreS: groups.Timings.RestoreS[g],
		}
		if opts.Mode == "auto" {
			if resolved == "generate" {
				// resolved already applied
			}
		}
		if resolved == "generate" {
			first := append([]float32(nil), probe.FirstLogits...)
			genStart := time.Now()
			gen, err := GenerateGreedy(loaded.Model, loaded.Tokenizer, st, first, GenOptions{MaxNewTokens: opts.MaxNewTokens})
			if err != nil {
				return nil, err
			}
			o.generateS = time.Since(genStart).Seconds()
			topFirst, err := metrics.Top1(first)
			if err != nil {
				return nil, err
			}
			if gen.FirstTokenID != topFirst {
				return nil, fmt.Errorf("%w: %s: %s generation first token %d != first logits argmax %d",
					modelio.ErrInvalid, c.CaseID, g, gen.FirstTokenID, topFirst)
			}
			genCopy := gen
			o.gen = &genCopy
		}
		obs[g] = o
		orderedObs = append(orderedObs, o)
		logitsMap[g] = append([]float32(nil), probe.FirstLogits...)
	}
	_ = orderedObs

	cm, err := metrics.ComputeCaseMetrics(logitsMap)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", c.CaseID, err)
	}
	if cm.Top1MismatchA != 0 || cm.KLA != 0 {
		return nil, fmt.Errorf("%w: A self-reference metrics are not zero", modelio.ErrInvalid)
	}
	preferred := map[string]int32{"A": cm.Top1A, "B": cm.Top1B, "C": cm.Top1C, "D": cm.Top1D}
	klBy := map[string]float64{"A": cm.KLA, "B": cm.KLB, "C": cm.KLC, "D": cm.KLD}
	mismatchBy := map[string]int{"A": cm.Top1MismatchA, "B": cm.Top1MismatchB, "C": cm.Top1MismatchC, "D": cm.Top1MismatchD}

	rows := make([]GroupRow, 0, 4)
	for _, g := range []string{"A", "B", "C", "D"} {
		o := obs[g]
		row := GroupRow{
			CaseID: c.CaseID, TaskID: c.TaskID, Kind: c.Kind, Group: g,
			PreferredTokenA:       preferred["A"],
			Top1Mismatch:          mismatchBy[g],
			KLAtoG:                klBy[g],
			KL:                    klBy[g],
			QuestionStartPosition: o.probe.QuestionStart,
			KVLenAfterProbe:       o.probe.KVLengthAfter,
			StatePosAfter:         o.probe.KVLengthAfter,
			ProbeS:                o.probeS,
			RestoreS:              o.restoreS,
			Mode:                  resolved,
			Error:                 "",
		}
		if resolved == "generate" {
			if o.gen == nil {
				return nil, fmt.Errorf("%w: %s: %s missing generation result", modelio.ErrInvalid, c.CaseID, g)
			}
			gen := *o.gen
			if err := ValidateGenResultForModel(gen, opts.MaxNewTokens, cfg.VocabSize, loaded.Tokenizer.EOSToken(), loaded.Tokenizer); err != nil {
				return nil, err
			}
			row.Generated = true
			row.FirstTokenID = gen.FirstTokenID
			row.GeneratedIDs = append([]int32(nil), gen.GeneratedIDs...)
			row.AnswerIDs = append([]int32(nil), gen.AnswerIDs...)
			row.GeneratedTokens = gen.GeneratedTokens
			row.AnswerTokens = gen.AnswerTokens
			row.EOSHit = gen.EOSHit
			row.StopReason = gen.StopReason
			row.Text = gen.Text
			row.GenerateS = o.generateS
		} else {
			row.Generated = false
			row.FirstTokenID = preferred[g]
			row.GeneratedIDs = []int32{}
			row.AnswerIDs = []int32{}
			row.GeneratedTokens = 0
			row.AnswerTokens = 0
			row.EOSHit = false
			row.StopReason = ""
			row.Text = ""
			row.GenerateS = 0
		}
		rows = append(rows, row)
	}

	var stateRows []statekit.StateRow
	if opts.StateStats {
		modelName := opts.ModelName
		if modelName == "" {
			modelName = loaded.Info.Path
		}
		stateRows, err = statekit.HeadStatsRows(c.CaseID, c.TaskID, c.Kind, modelName, strings.ToLower(opts.KVFormat.String()), c.D, loaded.Layout, oldRaw, exactRaw)
		if err != nil {
			return nil, err
		}
	}
	probeTotal := 0.0
	generateTotal := 0.0
	for _, o := range orderedObs {
		probeTotal += o.probeS
		generateTotal += o.generateS
	}
	pair := PairedRow{
		TaskID: c.TaskID, CaseID: c.CaseID, Kind: c.Kind, Delta: delta, D: c.D,
		Position: c.Position, Family: c.Family, Direction: c.Direction, Split: c.Split,
		KLA: cm.KLA, KLB: cm.KLB, KLC: cm.KLC, KLD: cm.KLD,
		Top1A: cm.Top1MismatchA, Top1B: cm.Top1MismatchB, Top1C: cm.Top1MismatchC, Top1D: cm.Top1MismatchD,
		PreferredTokenA: cm.Top1A, PreferredTokenB: cm.Top1B, PreferredTokenC: cm.Top1C, PreferredTokenD: cm.Top1D,
		KVIncrement: cm.KVIncrement, RecIncrement: cm.RecIncrement, JointIncrement: cm.JointIncrement,
		MKV: cm.MKV, MS: cm.MS, Interaction: cm.Interaction, G: cm.G, KVRestoreDelta: cm.KVRestoreDelta,
		KLDToAdd: cm.KLDToAdd, KLAToAdd: cm.KLAToAdd, NegativeClamps: cm.NegativeClamps,
		QuestionStartPosition: editedLen,
		PrefillOldS:           prefillOldS, PrefillEditedS: prefillEditedS,
		SnapshotOldS: groups.Timings.SnapshotOldS, SnapshotEditedS: groups.Timings.SnapshotEditedS,
		DropS: groups.Timings.DropS, RestoreTotalS: groups.Timings.RestoreTotalS,
		ProbeTotalS: probeTotal, GenerateTotalS: generateTotal,
		ElapsedS: time.Since(caseStart).Seconds(), Error: "",
	}
	// Ensure no NaN/Inf slipped into timing/scalar fields.
	for _, v := range []float64{prefillOldS, prefillEditedS, groups.Timings.SnapshotOldS, groups.Timings.SnapshotEditedS,
		groups.Timings.DropS, groups.Timings.RestoreTotalS, probeTotal, generateTotal, pair.ElapsedS,
		cm.KLA, cm.KLB, cm.KLC, cm.KLD, cm.KVIncrement, cm.RecIncrement, cm.JointIncrement, cm.MKV, cm.MS,
		cm.Interaction, cm.G, cm.KLDToAdd, cm.KLAToAdd} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("%w: %s: non-finite metric or timing", modelio.ErrInvalid, c.CaseID)
		}
	}
	return &CaseOutcome{
		Case: c, Groups: rows, Pair: pair, States: stateRows, Logits: logitsMap,
	}, nil
}
