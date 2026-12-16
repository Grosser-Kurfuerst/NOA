package harness

import (
	"fmt"
	"math"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
)

const (
	prefillLinearCoeff = 0.4297272135416667
	prefillQuadCoeff   = 0.00021813456217447902
	estimationModel    = "overview-5.2 prefill F(n)=0.4297272135416667*n+0.00021813456217447902*n^2; incremental steps for Q/generation"
)

// BudgetInfo is recorded in manifest/status and used for preflight gating.
type BudgetInfo struct {
	LimitSeconds     float64 `json:"limit_seconds"`
	EstimatedSeconds float64 `json:"estimated_seconds"`
	ElapsedSeconds   float64 `json:"elapsed_seconds"`
	RemainingSeconds float64 `json:"remaining_seconds"`
	EstimationModel  string  `json:"estimation_model"`
	PrefillRate      float64 `json:"prefill_rate"`
	DecodeRate       float64 `json:"decode_rate"`
	Fits             bool    `json:"fits"`
}

// PrefillSeconds models a fresh prefill of n tokens using the overview fit.
func PrefillSeconds(n int) float64 {
	if n <= 0 {
		return 0
	}
	f := float64(n)
	return prefillLinearCoeff*f + prefillQuadCoeff*f*f
}

// IncrementSeconds estimates extending an existing context from L by m tokens.
func IncrementSeconds(l, m int) float64 {
	if m <= 0 {
		return 0
	}
	return PrefillSeconds(l+m) - PrefillSeconds(l)
}

// EstimateCaseSeconds estimates one case's prefill/probe/generation cost.
func EstimateCaseSeconds(oldLen, editedLen, qLen, maxNewTokens int, resolvedMode string) float64 {
	if oldLen < 0 || editedLen < 0 || qLen < 0 || maxNewTokens < 0 {
		return math.Inf(1)
	}
	total := PrefillSeconds(oldLen) + PrefillSeconds(editedLen)
	total += 4 * IncrementSeconds(editedLen, qLen)
	if resolvedMode == "generate" && maxNewTokens > 1 {
		// Four groups may each generate up to maxNewTokens-1 additional
		// tokens after the first-token logits.
		total += 4 * IncrementSeconds(editedLen+qLen, maxNewTokens-1)
	}
	return total
}

// EstimateBatchSeconds estimates all cases in resolved mode order.
func EstimateBatchSeconds(cases []Case, mode string, maxNewTokens int) (float64, error) {
	var total float64
	for _, c := range cases {
		resolved, err := c.ResolveMode(mode)
		if err != nil {
			return 0, err
		}
		oldLen := len(c.PrefixIDs) + len(c.RemovedIDs) + len(c.SuffixIDs)
		editedLen := len(c.PrefixIDs) + len(c.SuffixIDs)
		est := EstimateCaseSeconds(oldLen, editedLen, len(c.QueryIDs), maxNewTokens, resolved)
		if math.IsNaN(est) || math.IsInf(est, 0) {
			return 0, fmt.Errorf("%w: non-finite estimate for %s", modelio.ErrBlocked, c.CaseID)
		}
		total += est
	}
	return total, nil
}

// NewBudget builds a budget record with explicit fit flag and rate descriptors.
func NewBudget(limit, estimated, elapsed, prefillTokens, decodeTokens float64) BudgetInfo {
	remaining := limit - elapsed
	fits := estimated <= limit && elapsed <= limit
	prefillRate := 0.0
	if estimated > 0 && prefillTokens > 0 {
		prefillRate = prefillTokens / estimated
	}
	decodeRate := 0.0
	if estimated > 0 && decodeTokens > 0 {
		decodeRate = decodeTokens / estimated
	}
	return BudgetInfo{
		LimitSeconds:     limit,
		EstimatedSeconds: estimated,
		ElapsedSeconds:   elapsed,
		RemainingSeconds: remaining,
		EstimationModel:  estimationModel,
		PrefillRate:      prefillRate,
		DecodeRate:       decodeRate,
		Fits:             fits,
	}
}

// EstimateSelfcheckSeconds provides a conservative preflight estimate for the
// 10-item selfcheck (per format, including fixture/verify replay and controls).
func EstimateSelfcheckSeconds() float64 {
	return 1500.0
}

// ValidateBudget checks that a budget record is internally consistent and
// finite before it is published or independently verified.
func ValidateBudget(b BudgetInfo) error {
	for name, v := range map[string]float64{
		"limit_seconds": b.LimitSeconds, "estimated_seconds": b.EstimatedSeconds,
		"elapsed_seconds": b.ElapsedSeconds, "remaining_seconds": b.RemainingSeconds,
		"prefill_rate": b.PrefillRate, "decode_rate": b.DecodeRate,
	} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%w: budget %s is non-finite", modelio.ErrInvalid, name)
		}
	}
	if b.LimitSeconds <= 0 || b.EstimatedSeconds < 0 || b.ElapsedSeconds < 0 || b.PrefillRate < 0 || b.DecodeRate < 0 {
		return fmt.Errorf("%w: budget numeric fields invalid", modelio.ErrInvalid)
	}
	if b.EstimationModel == "" {
		return fmt.Errorf("%w: budget estimation_model empty", modelio.ErrInvalid)
	}
	wantRemaining := b.LimitSeconds - b.ElapsedSeconds
	if math.Abs(b.RemainingSeconds-wantRemaining) > 1e-9 {
		return fmt.Errorf("%w: budget remaining_seconds %g != limit-elapsed %g", modelio.ErrInvalid, b.RemainingSeconds, wantRemaining)
	}
	wantFits := b.EstimatedSeconds <= b.LimitSeconds && b.ElapsedSeconds <= b.LimitSeconds
	if b.Fits != wantFits {
		return fmt.Errorf("%w: budget fits=%v inconsistent with estimated/elapsed/limit", modelio.ErrInvalid, b.Fits)
	}
	if b.Fits && (b.EstimatedSeconds > b.LimitSeconds || b.ElapsedSeconds > b.LimitSeconds) {
		return fmt.Errorf("%w: budget fits true exceeds limit", modelio.ErrInvalid)
	}
	return nil
}
