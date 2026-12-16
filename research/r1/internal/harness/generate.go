package harness

import (
	"fmt"
	"math"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// GenOptions configures the minimal greedy generation loop.
type GenOptions struct {
	MaxNewTokens int
	// R1 supports only tokenizer EOS as stop token; non-empty is rejected.
	StopTokens []int32
}

// GenResult mirrors the R0 complete-generation field semantics.
type GenResult struct {
	FirstTokenID    int32
	GeneratedIDs    []int32
	AnswerIDs       []int32
	GeneratedTokens int
	AnswerTokens    int
	EOSHit          bool
	StopReason      string
	Text            string
}

func allFinite(vals []float32) error {
	if len(vals) == 0 {
		return fmt.Errorf("%w: empty logits", modelio.ErrInvalid)
	}
	for i, v := range vals {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("%w: non-finite logit at %d", modelio.ErrInvalid, i)
		}
	}
	return nil
}

// GenerateGreedy continues from firstLogits on st using greedy argmax. The
// first generated token comes directly from firstLogits; EOS is not fed back.
func GenerateGreedy(model *qwen35.Model, tok *tokenizer.Tokenizer, st *qwen35.State, firstLogits []float32, opts GenOptions) (GenResult, error) {
	var res GenResult
	if model == nil || model.Config == nil || tok == nil || st == nil {
		return res, fmt.Errorf("%w: nil model/tokenizer/state", modelio.ErrInvalid)
	}
	if len(opts.StopTokens) != 0 {
		return res, fmt.Errorf("%w: explicit stop tokens are not supported in R1", modelio.ErrInvalidArgs)
	}
	if opts.MaxNewTokens < 1 {
		return res, fmt.Errorf("%w: max_new_tokens must be >= 1", modelio.ErrInvalidArgs)
	}
	vocab := model.Config.VocabSize
	if len(firstLogits) != vocab {
		return res, fmt.Errorf("%w: first logits length %d != vocab %d", modelio.ErrInvalid, len(firstLogits), vocab)
	}
	if err := allFinite(firstLogits); err != nil {
		return res, err
	}
	eos := tok.EOSToken()
	if eos < 0 || int(eos) >= vocab {
		return res, fmt.Errorf("%w: invalid EOS token %d for vocab %d", modelio.ErrInvalid, eos, vocab)
	}
	startPos := st.Pos
	if startPos < 1 || startPos > st.Capacity {
		return res, fmt.Errorf("%w: invalid starting position %d (capacity %d)", modelio.ErrInvalid, startPos, st.Capacity)
	}
	logits := append([]float32(nil), firstLogits...)
	generated := make([]int32, 0, opts.MaxNewTokens)
	stopReason := ""
	for step := 0; step < opts.MaxNewTokens; step++ {
		tokID := engine.Argmax(logits)
		if tokID < 0 || int(tokID) >= vocab {
			return res, fmt.Errorf("%w: generated token %d out of vocab %d", modelio.ErrInvalid, tokID, vocab)
		}
		generated = append(generated, tokID)
		if tokID == eos {
			stopReason = "eos"
			break
		}
		if step == opts.MaxNewTokens-1 {
			stopReason = "max_new_tokens"
			break
		}
		if st.Pos >= st.Capacity {
			return res, fmt.Errorf("%w: generation exhausted state capacity %d", modelio.ErrInvalid, st.Capacity)
		}
		before := st.Pos
		next, err := model.Step(tokID, st)
		if err != nil {
			return res, fmt.Errorf("%w: generation step: %v", modelio.ErrInvalid, err)
		}
		if st.Pos != before+1 {
			return res, fmt.Errorf("%w: generation position %d != %d", modelio.ErrInvalid, st.Pos, before+1)
		}
		if len(next) != vocab {
			return res, fmt.Errorf("%w: generated logits length %d != vocab %d", modelio.ErrInvalid, len(next), vocab)
		}
		if err := allFinite(next); err != nil {
			return res, err
		}
		logits = append(logits[:0], next...)
	}
	if stopReason == "" {
		return res, fmt.Errorf("%w: generation stopped without reason", modelio.ErrInvalid)
	}
	if st.Pos != startPos+len(generated)-1 {
		return res, fmt.Errorf("%w: generation advanced position to %d, want %d", modelio.ErrInvalid, st.Pos, startPos+len(generated)-1)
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
			return res, fmt.Errorf("%w: decode generated text: %v", modelio.ErrInvalid, err)
		}
		text = decoded
	}
	res = GenResult{
		FirstTokenID:    generated[0],
		GeneratedIDs:    append([]int32(nil), generated...),
		AnswerIDs:       append([]int32(nil), answer...),
		GeneratedTokens: len(generated),
		AnswerTokens:    len(answer),
		EOSHit:          eosHit,
		StopReason:      stopReason,
		Text:            text,
	}
	if err := ValidateGenResultForModel(res, opts.MaxNewTokens, vocab, eos, tok); err != nil {
		return res, err
	}
	return res, nil
}

// ValidateGenResult enforces the exact R0 generation field invariants that do
// not depend on model tokenizer metadata (vocabulary size and EOS token).
func ValidateGenResult(res GenResult, maxNew int) error {
	if maxNew < 1 {
		return fmt.Errorf("%w: maxNew must be >= 1", modelio.ErrInvalid)
	}
	if res.StopReason != "eos" && res.StopReason != "max_new_tokens" {
		return fmt.Errorf("%w: invalid stop_reason %q", modelio.ErrInvalid, res.StopReason)
	}
	if res.GeneratedTokens != len(res.GeneratedIDs) || res.AnswerTokens != len(res.AnswerIDs) {
		return fmt.Errorf("%w: token counts do not match id slices", modelio.ErrInvalid)
	}
	if res.GeneratedTokens < 1 || res.GeneratedTokens > maxNew {
		return fmt.Errorf("%w: generated_tokens %d outside [1,%d]", modelio.ErrInvalid, res.GeneratedTokens, maxNew)
	}
	if len(res.GeneratedIDs) == 0 {
		return fmt.Errorf("%w: generated_ids is empty", modelio.ErrInvalid)
	}
	eosHit := res.EOSHit
	if (res.StopReason == "eos") != eosHit {
		return fmt.Errorf("%w: stop_reason=%q inconsistent with eos_hit=%v", modelio.ErrInvalid, res.StopReason, eosHit)
	}
	if res.StopReason == "max_new_tokens" && (res.GeneratedTokens != maxNew || eosHit) {
		return fmt.Errorf("%w: max_new_tokens requires generated_tokens=%d and eos_hit=false", modelio.ErrInvalid, maxNew)
	}
	wantAnswer := res.GeneratedTokens
	if eosHit {
		wantAnswer--
	}
	if res.AnswerTokens != wantAnswer {
		return fmt.Errorf("%w: answer_tokens %d != expected %d", modelio.ErrInvalid, res.AnswerTokens, wantAnswer)
	}
	if res.FirstTokenID != res.GeneratedIDs[0] {
		return fmt.Errorf("%w: first_token_id %d != generated_ids[0] %d", modelio.ErrInvalid, res.FirstTokenID, res.GeneratedIDs[0])
	}
	for i := 0; i < res.AnswerTokens; i++ {
		if res.AnswerIDs[i] != res.GeneratedIDs[i] {
			return fmt.Errorf("%w: answer ids are not generated ids prefix", modelio.ErrInvalid)
		}
		if res.AnswerIDs[i] < 0 {
			return fmt.Errorf("%w: negative answer token id", modelio.ErrInvalid)
		}
	}
	for _, id := range res.GeneratedIDs {
		if id < 0 {
			return fmt.Errorf("%w: negative generated token id", modelio.ErrInvalid)
		}
	}
	return nil
}

// ValidateGenResultForModel additionally checks tokenizer-dependent
// invariants: all token IDs are within [0, vocab), the declared EOS is the
// actual final EOS token when stop_reason is "eos", no EOS token occurs
// elsewhere, and text exactly equals tokenizer.Decode(answer_ids).
func ValidateGenResultForModel(res GenResult, maxNew, vocab int, eos int32, tok *tokenizer.Tokenizer) error {
	if vocab <= 0 {
		return fmt.Errorf("%w: invalid vocab size %d", modelio.ErrInvalid, vocab)
	}
	if eos < 0 || int(eos) >= vocab {
		return fmt.Errorf("%w: invalid EOS token %d for vocab %d", modelio.ErrInvalid, eos, vocab)
	}
	if err := ValidateGenResult(res, maxNew); err != nil {
		return err
	}
	for i, id := range res.GeneratedIDs {
		if id < 0 || int(id) >= vocab {
			return fmt.Errorf("%w: generated_ids[%d]=%d outside vocab [0,%d)", modelio.ErrInvalid, i, id, vocab)
		}
	}
	if res.StopReason == "eos" {
		if res.GeneratedIDs[len(res.GeneratedIDs)-1] != eos {
			return fmt.Errorf("%w: stop_reason=eos but final generated token %d != EOS %d", modelio.ErrInvalid, res.GeneratedIDs[len(res.GeneratedIDs)-1], eos)
		}
		for i := 0; i < len(res.GeneratedIDs)-1; i++ {
			if res.GeneratedIDs[i] == eos {
				return fmt.Errorf("%w: EOS token %d appears mid-generation at index %d", modelio.ErrInvalid, eos, i)
			}
		}
	} else {
		for i, id := range res.GeneratedIDs {
			if id == eos {
				return fmt.Errorf("%w: EOS token %d appears in max_new_tokens generation at index %d", modelio.ErrInvalid, eos, i)
			}
		}
	}
	if tok != nil {
		decoded, err := tok.Decode(res.AnswerIDs)
		if err != nil {
			return fmt.Errorf("%w: decode answer_ids: %v", modelio.ErrInvalid, err)
		}
		if decoded != res.Text {
			return fmt.Errorf("%w: text does not equal Decode(answer_ids): recorded=%q decoded=%q", modelio.ErrInvalid, res.Text, decoded)
		}
	}
	return nil
}
