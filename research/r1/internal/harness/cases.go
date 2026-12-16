package harness

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
)

var caseIDPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

// Case is one validated R0 explore case with its original JSON line preserved.
type Case struct {
	CaseID     string
	TaskID     string
	Split      string
	Kind       string
	Family     string
	Direction  string
	Position   string
	Delta      int
	D          int
	PrefixIDs  []int32
	RemovedIDs []int32
	SuffixIDs  []int32
	QueryIDs   []int32
	RawLine    []byte
}

// CaseSet is a validated ordered selection of cases plus source identity.
type CaseSet struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Cases  []Case `json:"-"`
}

func (c Case) OldIDs() []int32 {
	out := make([]int32, 0, len(c.PrefixIDs)+len(c.RemovedIDs)+len(c.SuffixIDs))
	out = append(out, c.PrefixIDs...)
	out = append(out, c.RemovedIDs...)
	out = append(out, c.SuffixIDs...)
	return out
}

func (c Case) EditedIDs() []int32 {
	out := make([]int32, 0, len(c.PrefixIDs)+len(c.SuffixIDs))
	out = append(out, c.PrefixIDs...)
	out = append(out, c.SuffixIDs...)
	return out
}

// ResolveMode applies --mode auto: BEHAVIOR or case_id starting with "c-" is
// full generation; everything else is a first-step probe.
func (c Case) ResolveMode(mode string) (string, error) {
	switch mode {
	case "probe", "generate":
		return mode, nil
	case "", "auto":
		if c.Kind == "BEHAVIOR" || strings.HasPrefix(c.CaseID, "c-") {
			return "generate", nil
		}
		return "probe", nil
	default:
		return "", fmt.Errorf("%w: invalid mode %q", modelio.ErrInvalidArgs, mode)
	}
}

func containsHoldout(path string) bool {
	low := strings.ToLower(path)
	if strings.Contains(low, "holdout") {
		return true
	}
	return false
}

func parseIDArray(raw json.RawMessage, field, caseID string) ([]int32, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, fmt.Errorf("%w: %s: %s must be an integer array", modelio.ErrInvalidCases, caseID, field)
	}
	var vals []int64
	if err := json.Unmarshal(trimmed, &vals); err != nil {
		return nil, fmt.Errorf("%w: %s: %s must be a one-dimensional integer array: %v", modelio.ErrInvalidCases, caseID, field, err)
	}
	if vals == nil {
		return nil, fmt.Errorf("%w: %s: %s must not be null", modelio.ErrInvalidCases, caseID, field)
	}
	out := make([]int32, len(vals))
	for i, v := range vals {
		if v < 0 || v > int64(^uint32(0)>>1) {
			return nil, fmt.Errorf("%w: %s: %s[%d]=%d is out of int32/non-negative range", modelio.ErrInvalidCases, caseID, field, i, v)
		}
		out[i] = int32(v)
	}
	return out, nil
}

func parseOptionalInt(raw json.RawMessage) (int, bool, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		return 0, false, nil
	}
	var v int64
	if err := json.Unmarshal(raw, &v); err != nil {
		return 0, false, fmt.Errorf("not an integer: %v", err)
	}
	if v < 0 || v > int64(^uint(0)>>1) {
		return 0, false, fmt.Errorf("out of range: %d", v)
	}
	return int(v), true, nil
}

func parseOptionalString(raw json.RawMessage) (string, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		return "", nil
	}
	if string(bytes.TrimSpace(raw)) == "null" {
		return "", nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return "", err
	}
	return s, nil
}

// ParseCaseLine validates one JSONL case line. Raw bytes are preserved for
// exact output copies.
func ParseCaseLine(line []byte) (Case, error) {
	trimmed := bytes.TrimSpace(line)
	if len(trimmed) == 0 {
		return Case{}, fmt.Errorf("%w: empty case line", modelio.ErrInvalidCases)
	}
	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &rawMap); err != nil {
		return Case{}, fmt.Errorf("%w: invalid JSON case line: %v", modelio.ErrInvalidCases, err)
	}
	var c Case
	getString := func(key string, required bool) (string, error) {
		raw, ok := rawMap[key]
		if !ok {
			if required {
				return "", fmt.Errorf("%w: missing %s", modelio.ErrInvalidCases, key)
			}
			return "", nil
		}
		s, err := parseOptionalString(raw)
		if err != nil {
			return "", fmt.Errorf("%w: %s must be a string: %v", modelio.ErrInvalidCases, key, err)
		}
		if required && (s == "" || string(bytes.TrimSpace(raw)) == "null") {
			return "", fmt.Errorf("%w: %s must be a non-empty string", modelio.ErrInvalidCases, key)
		}
		return s, nil
	}
	var err error
	if c.CaseID, err = getString("case_id", true); err != nil {
		return Case{}, err
	}
	if !caseIDPattern.MatchString(c.CaseID) {
		return Case{}, fmt.Errorf("%w: invalid case_id %q", modelio.ErrInvalidCases, c.CaseID)
	}
	if c.TaskID, err = getString("task_id", true); err != nil {
		return Case{}, err
	}
	if c.Split, err = getString("split", true); err != nil {
		return Case{}, err
	}
	if c.Split != "explore" {
		return Case{}, fmt.Errorf("%w: %s: split %q is not explore", modelio.ErrInvalidCases, c.CaseID, c.Split)
	}
	if c.Kind, err = getString("kind", false); err != nil {
		return Case{}, err
	}
	if c.Family, err = getString("family", false); err != nil {
		return Case{}, err
	}
	if c.Direction, err = getString("direction", false); err != nil {
		return Case{}, err
	}
	if c.Position, err = getString("position", false); err != nil {
		return Case{}, err
	}
	if c.Family == "" {
		if rawSource, ok := rawMap["source"]; ok {
			var src map[string]json.RawMessage
			if err := json.Unmarshal(rawSource, &src); err == nil {
				if rawFam, ok := src["family"]; ok {
					if fam, err := parseOptionalString(rawFam); err == nil {
						c.Family = fam
					}
				}
			}
		}
	}
	requiredArrays := []struct {
		name string
		dst  *[]int32
	}{{"prefix_ids", &c.PrefixIDs}, {"removed_ids", &c.RemovedIDs}, {"suffix_ids", &c.SuffixIDs}, {"query_ids", &c.QueryIDs}}
	for _, item := range requiredArrays {
		raw, ok := rawMap[item.name]
		if !ok {
			return Case{}, fmt.Errorf("%w: %s: missing %s", modelio.ErrInvalidCases, c.CaseID, item.name)
		}
		ids, err := parseIDArray(raw, item.name, c.CaseID)
		if err != nil {
			return Case{}, err
		}
		*item.dst = ids
	}
	if len(c.QueryIDs) == 0 {
		return Case{}, fmt.Errorf("%w: %s: query_ids must be non-empty", modelio.ErrInvalidCases, c.CaseID)
	}
	delta, deltaPresent, err := parseOptionalInt(rawMap["delta"])
	if err != nil {
		return Case{}, fmt.Errorf("%w: %s: delta %v", modelio.ErrInvalidCases, c.CaseID, err)
	}
	d, dPresent, err := parseOptionalInt(rawMap["d"])
	if err != nil {
		return Case{}, fmt.Errorf("%w: %s: d %v", modelio.ErrInvalidCases, c.CaseID, err)
	}
	if deltaPresent && delta != len(c.RemovedIDs) {
		return Case{}, fmt.Errorf("%w: %s: delta=%d != len(removed_ids)=%d",
			modelio.ErrInvalidCases, c.CaseID, delta, len(c.RemovedIDs))
	}
	if dPresent && d != len(c.SuffixIDs) {
		return Case{}, fmt.Errorf("%w: %s: d=%d != len(suffix_ids)=%d",
			modelio.ErrInvalidCases, c.CaseID, d, len(c.SuffixIDs))
	}
	c.Delta = len(c.RemovedIDs)
	c.D = len(c.SuffixIDs)
	c.RawLine = append([]byte(nil), trimmed...)
	return c, nil
}

// AllowedExperimentCaseRelPaths are the only five explore case files
// permitted for real R1 experiments (overview.md section 4.1).
var AllowedExperimentCaseRelPaths = []string{
	"b/matrix/cases.jsonl",
	"b/distance/cases.jsonl",
	"supplement/position/cases.jsonl",
	"supplement/behavior/cases.jsonl",
	"c/explore.jsonl",
}

const frozenR0RunID = "20261215T060127Z"

func defaultExperimentCasesRoot() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("%w: resolve user home for frozen R0 cases root: %v", modelio.ErrBlocked, err)
	}
	return filepath.Join(home, "noa-research", "runs", frozenR0RunID), nil
}

func allowedExperimentRelInRoot(absPath, rootAbs string) string {
	for _, rel := range AllowedExperimentCaseRelPaths {
		if absPath == filepath.Join(rootAbs, filepath.FromSlash(rel)) {
			return rel
		}
	}
	return ""
}

// validateExperimentCasesPathWithRoot binds the lexical absolute path and its
// real symlink target to one of the five explore files directly under the
// frozen R0 run directory. It never opens the file. Tests may inject an
// isolated temporary root through this internal helper; the CLI only calls the
// default frozen root.
func validateExperimentCasesPathWithRoot(path, frozenRoot string) (string, string, error) {
	if path == "" {
		return "", "", fmt.Errorf("%w: empty cases path", modelio.ErrInvalidCases)
	}
	clean := filepath.Clean(path)
	if containsHoldout(clean) {
		return "", "", fmt.Errorf("%w: holdout path is forbidden: %s", modelio.ErrInvalidCases, clean)
	}
	abs, err := filepath.Abs(clean)
	if err != nil {
		return "", "", fmt.Errorf("%w: resolve cases path: %v", modelio.ErrInvalidCases, err)
	}
	if containsHoldout(abs) {
		return "", "", fmt.Errorf("%w: holdout path is forbidden: %s", modelio.ErrInvalidCases, abs)
	}
	if frozenRoot == "" {
		return "", "", fmt.Errorf("%w: empty frozen R0 cases root", modelio.ErrInvalidCases)
	}
	rootAbs, err := filepath.Abs(filepath.Clean(frozenRoot))
	if err != nil {
		return "", "", fmt.Errorf("%w: resolve frozen R0 cases root: %v", modelio.ErrInvalidCases, err)
	}
	if containsHoldout(rootAbs) {
		return "", "", fmt.Errorf("%w: frozen R0 cases root contains holdout: %s", modelio.ErrInvalidCases, rootAbs)
	}
	rel := allowedExperimentRelInRoot(abs, rootAbs)
	if rel == "" {
		return "", "", fmt.Errorf("%w: cases path is not one of the five allowed explore files under frozen R0 root %s: %s", modelio.ErrInvalidCases, rootAbs, abs)
	}
	rootResolved, err := filepath.EvalSymlinks(rootAbs)
	if err != nil {
		if os.IsNotExist(err) {
			return abs, "", fmt.Errorf("%w: frozen R0 cases root missing: %v", modelio.ErrBlocked, err)
		}
		return "", "", fmt.Errorf("%w: resolve frozen R0 cases root symlink: %v", modelio.ErrInvalidCases, err)
	}
	rootInfo, err := os.Stat(rootResolved)
	if err != nil {
		if os.IsNotExist(err) {
			return abs, "", fmt.Errorf("%w: frozen R0 cases root missing: %v", modelio.ErrBlocked, err)
		}
		return "", "", fmt.Errorf("%w: stat frozen R0 cases root: %v", modelio.ErrInvalidCases, err)
	}
	if !rootInfo.IsDir() {
		return "", "", fmt.Errorf("%w: frozen R0 cases root is not a directory: %s", modelio.ErrBlocked, rootAbs)
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		if os.IsNotExist(err) {
			return abs, "", fmt.Errorf("%w: cases file missing: %v", modelio.ErrBlocked, err)
		}
		return "", "", fmt.Errorf("%w: resolve cases symlink: %v", modelio.ErrInvalidCases, err)
	}
	if containsHoldout(resolved) {
		return "", "", fmt.Errorf("%w: holdout path is forbidden: %s", modelio.ErrInvalidCases, resolved)
	}
	expectedResolved := filepath.Join(rootResolved, filepath.FromSlash(rel))
	if resolved != expectedResolved {
		return "", "", fmt.Errorf("%w: cases path real target is not the frozen R0 allowed file: %s -> %s (want %s)", modelio.ErrInvalidCases, abs, resolved, expectedResolved)
	}
	info, err := os.Stat(resolved)
	if err != nil {
		if os.IsNotExist(err) {
			return abs, "", fmt.Errorf("%w: cases file missing: %v", modelio.ErrBlocked, err)
		}
		return "", "", fmt.Errorf("%w: stat cases file: %v", modelio.ErrInvalidCases, err)
	}
	if !info.Mode().IsRegular() {
		return "", "", fmt.Errorf("%w: cases path is not a regular file: %s", modelio.ErrInvalidCases, resolved)
	}
	return abs, resolved, nil
}

// ValidateExperimentCasesPath canonicalizes path and verifies both the
// lexical absolute path and its real symlink target identify one of the five
// allowed explore files directly under the frozen R0 run directory
// (~/noa-research/runs/20261215T060127Z). It never opens the file.
func ValidateExperimentCasesPath(path string) (string, string, error) {
	root, err := defaultExperimentCasesRoot()
	if err != nil {
		return "", "", err
	}
	return validateExperimentCasesPathWithRoot(path, root)
}

func loadCasesCore(path string, requested []string) (*CaseSet, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, fmt.Errorf("%w: cases file missing: %v", modelio.ErrBlocked, err)
		}
		return nil, fmt.Errorf("%w: read cases file: %v", modelio.ErrBlocked, err)
	}
	sum := sha256.Sum256(data)
	set := &CaseSet{Path: path, SHA256: hex.EncodeToString(sum[:])}
	seen := make(map[string]int)
	fileOrder := make([]int, 0)
	lines := bytes.Split(data, []byte("\n"))
	for idx, line := range lines {
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		c, err := ParseCaseLine(line)
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", idx+1, err)
		}
		if _, dup := seen[c.CaseID]; dup {
			return nil, fmt.Errorf("%w: duplicate case_id %q", modelio.ErrInvalidCases, c.CaseID)
		}
		seen[c.CaseID] = len(set.Cases)
		set.Cases = append(set.Cases, c)
		fileOrder = append(fileOrder, len(set.Cases)-1)
	}
	if len(set.Cases) == 0 {
		return nil, fmt.Errorf("%w: cases file has no cases", modelio.ErrInvalidCases)
	}
	if len(requested) == 0 {
		return set, nil
	}
	selected := make([]Case, 0, len(requested))
	reqSeen := make(map[string]struct{}, len(requested))
	for _, id := range requested {
		if id == "" {
			return nil, fmt.Errorf("%w: empty requested case_id", modelio.ErrInvalidCases)
		}
		if _, dup := reqSeen[id]; dup {
			return nil, fmt.Errorf("%w: duplicate requested case_id %q", modelio.ErrInvalidCases, id)
		}
		reqSeen[id] = struct{}{}
		idx, ok := seen[id]
		if !ok {
			return nil, fmt.Errorf("%w: requested case_id %q is missing", modelio.ErrInvalidCases, id)
		}
		selected = append(selected, set.Cases[idx])
	}
	if len(selected) == 0 {
		return nil, fmt.Errorf("%w: no cases selected", modelio.ErrInvalidCases)
	}
	set.Cases = selected
	return set, nil
}

// LoadCases reads an R0 explore-case JSONL file and selects requested case IDs
// in requested order. If requested is nil/empty, file order is used. Holdout
// paths and non-explore rows are always rejected. This generic loader is kept
// for fixtures/tests; real experiment entry points must use
// LoadExperimentCases.
func LoadCases(path string, requested []string) (*CaseSet, error) {
	if path == "" {
		return nil, fmt.Errorf("%w: empty cases path", modelio.ErrInvalidCases)
	}
	clean := filepath.Clean(path)
	if containsHoldout(clean) {
		return nil, fmt.Errorf("%w: holdout path is forbidden: %s", modelio.ErrInvalidCases, clean)
	}
	abs, err := filepath.Abs(clean)
	if err != nil {
		return nil, fmt.Errorf("%w: resolve cases path: %v", modelio.ErrInvalidCases, err)
	}
	if containsHoldout(abs) {
		return nil, fmt.Errorf("%w: holdout path is forbidden: %s", modelio.ErrInvalidCases, abs)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		if containsHoldout(resolved) {
			return nil, fmt.Errorf("%w: holdout path is forbidden: %s", modelio.ErrInvalidCases, resolved)
		}
	}
	return loadCasesCore(clean, requested)
}

func loadExperimentCasesWithRoot(path, frozenRoot string, requested []string) (*CaseSet, error) {
	abs, _, err := validateExperimentCasesPathWithRoot(path, frozenRoot)
	if err != nil {
		return nil, err
	}
	return loadCasesCore(abs, requested)
}

// LoadExperimentCases is the strict real-experiment entry point: before
// opening the file it verifies canonical path + real symlink target are one
// of the five allowed explore files under the frozen R0 run directory, then
// loads and selects cases.
func LoadExperimentCases(path string, requested []string) (*CaseSet, error) {
	root, err := defaultExperimentCasesRoot()
	if err != nil {
		return nil, err
	}
	return loadExperimentCasesWithRoot(path, root, requested)
}

// ValidateCaseForModel checks token ID ranges and context capacity after the
// model vocabulary/context are known. Invalid IDs are ErrInvalid; lengths that
// exceed the model context are ErrBlocked.
func ValidateCaseForModel(c Case, vocab, contextLen, maxNewTokens int) error {
	if vocab <= 0 || contextLen <= 0 || maxNewTokens < 0 {
		return fmt.Errorf("%w: invalid model limits", modelio.ErrInvalid)
	}
	checkIDs := func(name string, ids []int32) error {
		for i, id := range ids {
			if id < 0 || int(id) >= vocab {
				return fmt.Errorf("%w: %s: %s[%d]=%d is outside vocab [0,%d)",
					modelio.ErrInvalid, c.CaseID, name, i, id, vocab)
			}
		}
		return nil
	}
	if err := checkIDs("prefix_ids", c.PrefixIDs); err != nil {
		return err
	}
	if err := checkIDs("removed_ids", c.RemovedIDs); err != nil {
		return err
	}
	if err := checkIDs("suffix_ids", c.SuffixIDs); err != nil {
		return err
	}
	if err := checkIDs("query_ids", c.QueryIDs); err != nil {
		return err
	}
	oldLen := len(c.PrefixIDs) + len(c.RemovedIDs) + len(c.SuffixIDs)
	editedLen := len(c.PrefixIDs) + len(c.SuffixIDs)
	if oldLen > contextLen {
		return fmt.Errorf("%w: %s: old length %d exceeds context %d", modelio.ErrBlocked, c.CaseID, oldLen, contextLen)
	}
	need := editedLen + len(c.QueryIDs) + maxNewTokens
	if need > contextLen {
		return fmt.Errorf("%w: %s: edited+Q+maxNewTokens length %d exceeds context %d",
			modelio.ErrBlocked, c.CaseID, need, contextLen)
	}
	return nil
}
