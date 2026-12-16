package metrics

import (
	"fmt"
	"math"
	"math/rand"
	"sort"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
)

// Observation is one case-level scalar tagged with its task_id.
type Observation struct {
	TaskID string
	Value  float64
}

// TaskClusterCI summarizes a task-clustered bootstrap interval.
type TaskClusterCI struct {
	Tasks       int     `json:"tasks"`
	Observations int    `json:"observations"`
	Resamples   int     `json:"resamples"`
	Seed        int64   `json:"seed"`
	Estimable   bool    `json:"estimable"`
	Point       float64 `json:"point"`
	Low         float64 `json:"low"`
	High        float64 `json:"high"`
}

func mean(vals []float64) (float64, error) {
	if len(vals) == 0 {
		return 0, fmt.Errorf("%w: empty values", modelio.ErrInvalid)
	}
	var sum float64
	for _, v := range vals {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, fmt.Errorf("%w: non-finite value", modelio.ErrInvalid)
		}
		sum += v
	}
	return sum / float64(len(vals)), nil
}

// Mean returns the arithmetic mean, rejecting empty/non-finite inputs.
func Mean(vals []float64) (float64, error) { return mean(vals) }

// Median returns the median, rejecting empty/non-finite inputs.
func Median(vals []float64) (float64, error) {
	if len(vals) == 0 {
		return 0, fmt.Errorf("%w: empty values", modelio.ErrInvalid)
	}
	cp := make([]float64, len(vals))
	for i, v := range vals {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, fmt.Errorf("%w: non-finite value", modelio.ErrInvalid)
		}
		cp[i] = v
	}
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid], nil
	}
	return (cp[mid-1] + cp[mid]) / 2, nil
}

// BootstrapTaskCI resamples whole task_id clusters with replacement, fixed
// seed and configured resample count. A single task (or zero tasks) is marked
// not estimable and reports its point estimate for low/high as the spec's
// "single-task stratum lists paired differences only".
func BootstrapTaskCI(obs []Observation, seed int64, resamples int) (TaskClusterCI, error) {
	ci := TaskClusterCI{Seed: seed, Resamples: resamples}
	if resamples <= 0 {
		return ci, fmt.Errorf("%w: bootstrap resamples must be positive", modelio.ErrInvalid)
	}
	byTask := make(map[string][]float64)
	for _, o := range obs {
		if o.TaskID == "" {
			return ci, fmt.Errorf("%w: empty task_id", modelio.ErrInvalid)
		}
		if math.IsNaN(o.Value) || math.IsInf(o.Value, 0) {
			return ci, fmt.Errorf("%w: non-finite observation", modelio.ErrInvalid)
		}
		byTask[o.TaskID] = append(byTask[o.TaskID], o.Value)
	}
	ci.Tasks = len(byTask)
	ci.Observations = len(obs)
	if len(obs) == 0 {
		return ci, fmt.Errorf("%w: no observations", modelio.ErrInvalid)
	}
	all := make([]float64, len(obs))
	for i := range obs {
		all[i] = obs[i].Value
	}
	pt, err := mean(all)
	if err != nil {
		return ci, err
	}
	ci.Point = pt
	if ci.Tasks < 2 {
		ci.Estimable = false
		ci.Low, ci.High = pt, pt
		return ci, nil
	}
	ci.Estimable = true
	tasks := make([]string, 0, len(byTask))
	for t := range byTask {
		tasks = append(tasks, t)
	}
	sort.Strings(tasks)
	rng := rand.New(rand.NewSource(seed))
	samples := make([]float64, resamples)
	for r := 0; r < resamples; r++ {
		var total float64
		var count int
		for j := 0; j < len(tasks); j++ {
			pick := tasks[rng.Intn(len(tasks))]
			vals := byTask[pick]
			for _, v := range vals {
				total += v
				count++
			}
		}
		samples[r] = total / float64(count)
	}
	sort.Float64s(samples)
	ci.Low = quantileSorted(samples, 0.025)
	ci.High = quantileSorted(samples, 0.975)
	return ci, nil
}

func quantileSorted(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return math.NaN()
	}
	if q <= 0 {
		return sorted[0]
	}
	if q >= 1 {
		return sorted[len(sorted)-1]
	}
	pos := q * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}
