package modelio

import "errors"

// Sentinel errors used across the R1-1A experiment platform. CLI exit codes
// map to these categories (2 args, 3 output exists, 4 invalid, 5 blocked).
var (
	ErrInvalidArgs      = errors.New("r1: invalid arguments")
	ErrOutputExists     = errors.New("r1: output already exists")
	ErrBlocked          = errors.New("r1: blocked")
	ErrInvalid          = errors.New("r1: invalid")
	ErrUnsupportedModel = errors.New("r1: unsupported model")
	ErrInvalidModel     = errors.New("r1: invalid model")
	ErrInvalidState     = errors.New("r1: invalid state")
	ErrInvalidEdit      = errors.New("r1: invalid edit")
	ErrSourceMutated    = errors.New("r1: source state mutated")
	ErrInvalidCases     = errors.New("r1: invalid cases")
)
