// Package testutil provides tiny synthetic models and GGUF fixtures for unit
// tests only. It intentionally imports no NOA production packages.
package testutil

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// TinyConfig returns a small dense hybrid config (1 recurrent + 1 full layer)
// suitable for fast synthetic tests.
func TinyConfig() *qwen35.Config {
	tokens := ByteTokens()
	return &qwen35.Config{
		Architecture:          qwen35.Architecture,
		BlockCount:            2,
		ContextLength:         128,
		HiddenSize:            8,
		FFNSize:               8,
		HeadCount:             1,
		KVHeadCount:           1,
		HeadDim:               4,
		ValueDim:              4,
		RoPEDim:               2,
		RoPESections:          [4]int{1, 0, 0, 0},
		RoPEFreqBase:          10000,
		RMSNormEps:            1e-5,
		VocabSize:             len(tokens),
		SSMConvKernel:         2,
		SSMStateSize:          2,
		SSMGroupCount:         1,
		SSMTimeStepRank:       1,
		SSMInnerSize:          2,
		FullAttentionInterval: 2,
	}
}

// Geometry4B returns the R1 4B dimensions used only for layout assertions.
func Geometry4B() *qwen35.Config {
	return &qwen35.Config{
		Architecture:          qwen35.Architecture,
		BlockCount:            32,
		ContextLength:         262144,
		HiddenSize:            2560,
		FFNSize:               9216,
		HeadCount:             16,
		KVHeadCount:           4,
		HeadDim:               256,
		ValueDim:              256,
		RoPEDim:               64,
		RoPESections:          [4]int{16, 16, 16, 16},
		RoPEFreqBase:          1e7,
		RMSNormEps:            1e-6,
		VocabSize:             248320,
		SSMConvKernel:         4,
		SSMStateSize:          128,
		SSMGroupCount:         16,
		SSMTimeStepRank:       32,
		SSMInnerSize:          4096,
		FullAttentionInterval: 4,
	}
}

// Geometry35B returns the R1 35B geometry used only for layout assertions.
func Geometry35B() *qwen35.Config {
	return &qwen35.Config{
		Architecture:          qwen35.MoEArchitecture,
		BlockCount:            40,
		ContextLength:         262144,
		HiddenSize:            2048,
		ExpertCount:           256,
		ExpertUsedCount:       8,
		ExpertFFNSize:         512,
		SharedFFNSize:         512,
		HeadCount:             16,
		KVHeadCount:           2,
		HeadDim:               256,
		ValueDim:              256,
		RoPEDim:               64,
		RoPESections:          [4]int{16, 16, 16, 16},
		RoPEFreqBase:          1e7,
		RMSNormEps:            1e-6,
		VocabSize:             248320,
		SSMConvKernel:         4,
		SSMStateSize:          128,
		SSMGroupCount:         16,
		SSMTimeStepRank:       32,
		SSMInnerSize:          4096,
		FullAttentionInterval: 4,
	}
}

func byteRune(b int) rune {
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

// ByteTokens returns the 256 byte-level tokens plus an EOS control token.
func ByteTokens() []string {
	out := make([]string, 0, 257)
	for b := 0; b < 256; b++ {
		out = append(out, string(byteRune(b)))
	}
	out = append(out, "<eos>")
	return out
}

// EOSID is the deterministic EOS token ID in ByteTokens.
const EOSID = 256

// tinyGGUF writes a complete synthetic qwen35 GGUF file.
type ggufBuilder struct {
	metadata []kv
	tensors  []tensorSpec
}

type kv struct {
	key string
	enc func(*bytes.Buffer)
}

type tensorSpec struct {
	name  string
	dims  []uint64
	bytes []byte
}

func encU32(b *bytes.Buffer, v uint32) { _ = binary.Write(b, binary.LittleEndian, v) }
func encU64(b *bytes.Buffer, v uint64) { _ = binary.Write(b, binary.LittleEndian, v) }
func encI64(b *bytes.Buffer, v int64)  { _ = binary.Write(b, binary.LittleEndian, v) }
func encStr(b *bytes.Buffer, s string) {
	encU64(b, uint64(len(s)))
	b.WriteString(s)
}
func encKVString(key, val string) kv {
	return kv{key: key, enc: func(b *bytes.Buffer) {
		encU32(b, uint32(gguf.MetaString))
		encStr(b, val)
	}}
}
func encKVUint32(key string, val uint32) kv {
	return kv{key: key, enc: func(b *bytes.Buffer) {
		encU32(b, uint32(gguf.MetaUint32))
		encU32(b, val)
	}}
}
func encKVI32(key string, val int32) kv {
	return kv{key: key, enc: func(b *bytes.Buffer) {
		encU32(b, uint32(gguf.MetaInt32))
		encU32(b, uint32(val))
	}}
}
func encKVFloat32(key string, val float32) kv {
	return kv{key: key, enc: func(b *bytes.Buffer) {
		encU32(b, uint32(gguf.MetaFloat32))
		encU32(b, math.Float32bits(val))
	}}
}
func encKVStringArray(key string, vals []string) kv {
	return kv{key: key, enc: func(b *bytes.Buffer) {
		encU32(b, uint32(gguf.MetaArray))
		encU32(b, uint32(gguf.MetaString))
		encU64(b, uint64(len(vals)))
		for _, v := range vals {
			encStr(b, v)
		}
	}}
}
func encKVI32Array(key string, vals []int32) kv {
	return kv{key: key, enc: func(b *bytes.Buffer) {
		encU32(b, uint32(gguf.MetaArray))
		encU32(b, uint32(gguf.MetaInt32))
		encU64(b, uint64(len(vals)))
		for _, v := range vals {
			encU32(b, uint32(v))
		}
	}}
}
func encKVFloat32Array(key string, vals []float32) kv {
	return kv{key: key, enc: func(b *bytes.Buffer) {
		encU32(b, uint32(gguf.MetaArray))
		encU32(b, uint32(gguf.MetaFloat32))
		encU64(b, uint64(len(vals)))
		for _, v := range vals {
			encU32(b, math.Float32bits(v))
		}
	}}
}

func f32Bytes(vals []float32) []byte {
	out := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func makeMat(cols, rows int, fn func(r, c int) float32) []byte {
	vals := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			vals[r*cols+c] = fn(r, c)
		}
	}
	return f32Bytes(vals)
}

func ones(n int) []byte {
	vals := make([]float32, n)
	for i := range vals {
		vals[i] = 1
	}
	return f32Bytes(vals)
}

func deterministic(r, c int) float32 {
	v := float32(((r+1)*7+(c+3)*5)%17-8) / 16
	if v == 0 {
		v = 0.0625
	}
	return v
}

func addTensor(b *ggufBuilder, name string, dims []uint64, data []byte) {
	b.tensors = append(b.tensors, tensorSpec{name: name, dims: dims, bytes: data})
}

// BuildTinyGGUF writes a complete synthetic qwen35 GGUF model with tokenizer
// metadata and returns its path. The model has 2 layers (recurrent then full).
func BuildTinyGGUF(tb testing.TB, path string) *qwen35.Config {
	return buildTinyGGUF(tb, path, nil)
}

// BuildTinyGGUFWithOutputEOS writes the same tiny model but replaces the EOS
// output row, which lets tests force a deterministic next-step EOS argmax.
func BuildTinyGGUFWithOutputEOS(tb testing.TB, path string, eosRow []float32) *qwen35.Config {
	return buildTinyGGUF(tb, path, eosRow)
}

func buildTinyGGUF(tb testing.TB, path string, eosRow []float32) *qwen35.Config {
	if tb != nil {
		tb.Helper()
	}
	cfg := TinyConfig()
	if eosRow != nil && len(eosRow) != cfg.HiddenSize {
		if tb != nil {
			tb.Fatalf("eosRow length %d != hidden %d", len(eosRow), cfg.HiddenSize)
		}
		panic("eosRow length mismatch")
	}
	tokens := ByteTokens()
	sectionsI32 := make([]int32, len(cfg.RoPESections))
	for i, v := range cfg.RoPESections {
		sectionsI32[i] = int32(v)
	}
	b := &ggufBuilder{}
	b.metadata = append(b.metadata,
		encKVString("general.architecture", qwen35.Architecture),
		encKVUint32("general.file_type", 0),
		encKVUint32("qwen35.block_count", uint32(cfg.BlockCount)),
		encKVUint32("qwen35.context_length", uint32(cfg.ContextLength)),
		encKVUint32("qwen35.embedding_length", uint32(cfg.HiddenSize)),
		encKVUint32("qwen35.feed_forward_length", uint32(cfg.FFNSize)),
		encKVUint32("qwen35.attention.head_count", uint32(cfg.HeadCount)),
		encKVUint32("qwen35.attention.head_count_kv", uint32(cfg.KVHeadCount)),
		encKVUint32("qwen35.attention.key_length", uint32(cfg.HeadDim)),
		encKVUint32("qwen35.attention.value_length", uint32(cfg.ValueDim)),
		encKVUint32("qwen35.rope.dimension_count", uint32(cfg.RoPEDim)),
		encKVFloat32("qwen35.rope.freq_base", float32(cfg.RoPEFreqBase)),
		encKVFloat32("qwen35.attention.layer_norm_rms_epsilon", cfg.RMSNormEps),
		encKVUint32("qwen35.ssm.conv_kernel", uint32(cfg.SSMConvKernel)),
		encKVUint32("qwen35.ssm.state_size", uint32(cfg.SSMStateSize)),
		encKVUint32("qwen35.ssm.group_count", uint32(cfg.SSMGroupCount)),
		encKVUint32("qwen35.ssm.time_step_rank", uint32(cfg.SSMTimeStepRank)),
		encKVUint32("qwen35.ssm.inner_size", uint32(cfg.SSMInnerSize)),
		encKVUint32("qwen35.full_attention_interval", uint32(cfg.FullAttentionInterval)),
		encKVI32Array("qwen35.rope.dimension_sections", sectionsI32),
		encKVString("tokenizer.ggml.model", "gpt2"),
		encKVString("tokenizer.ggml.pre", "qwen2"),
		encKVStringArray("tokenizer.ggml.tokens", tokens),
		encKVStringArray("tokenizer.ggml.merges", []string{}),
		encKVUint32("tokenizer.ggml.eos_token_id", EOSID),
		encKVString("tokenizer.chat_template", "synthetic-{{messages}}"),
	)
	types := make([]int32, len(tokens))
	for i := range types {
		types[i] = 1
	}
	types[EOSID] = 3
	b.metadata = append(b.metadata, encKVI32Array("tokenizer.ggml.token_type", types))

	vocab := cfg.VocabSize
	hidden := cfg.HiddenSize
	addTensor(b, "token_embd.weight", []uint64{uint64(hidden), uint64(vocab)},
		makeMat(hidden, vocab, func(r, c int) float32 {
			return deterministic(r+1, c)
		}))
	addTensor(b, "output_norm.weight", []uint64{uint64(hidden)}, ones(hidden))
	// Output weight is explicit so LM logits respond to hidden state.
	addTensor(b, "output.weight", []uint64{uint64(hidden), uint64(vocab)},
		makeMat(hidden, vocab, func(r, c int) float32 {
			if r == EOSID && eosRow != nil {
				return eosRow[c]
			}
			return deterministic(r+3, c+2)
		}))
	convDim := 2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize
	for i := 0; i < cfg.BlockCount; i++ {
		prefix := fmt.Sprintf("blk.%d.", i)
		addTensor(b, prefix+"attn_norm.weight", []uint64{uint64(hidden)}, ones(hidden))
		addTensor(b, prefix+"post_attention_norm.weight", []uint64{uint64(hidden)}, ones(hidden))
		if cfg.IsRecurrent(i) {
			addTensor(b, prefix+"attn_qkv.weight", []uint64{uint64(hidden), uint64(convDim)}, makeMat(hidden, convDim, deterministic))
			addTensor(b, prefix+"attn_gate.weight", []uint64{uint64(hidden), uint64(cfg.SSMInnerSize)}, makeMat(hidden, cfg.SSMInnerSize, deterministic))
			addTensor(b, prefix+"ssm_out.weight", []uint64{uint64(cfg.SSMInnerSize), uint64(hidden)}, makeMat(cfg.SSMInnerSize, hidden, deterministic))
			addTensor(b, prefix+"ssm_beta.weight", []uint64{uint64(hidden), uint64(cfg.SSMTimeStepRank)}, makeMat(hidden, cfg.SSMTimeStepRank, func(r, c int) float32 { return 0.5 }))
			addTensor(b, prefix+"ssm_alpha.weight", []uint64{uint64(hidden), uint64(cfg.SSMTimeStepRank)}, makeMat(hidden, cfg.SSMTimeStepRank, func(r, c int) float32 { return -0.1 }))
			conv := make([]float32, cfg.SSMConvKernel*convDim)
			for j := range conv {
				conv[j] = 0.5
			}
			addTensor(b, prefix+"ssm_conv1d.weight", []uint64{uint64(len(conv))}, f32Bytes(conv))
			addTensor(b, prefix+"ssm_dt.bias", []uint64{uint64(cfg.SSMTimeStepRank)}, f32Bytes([]float32{0.2}))
			addTensor(b, prefix+"ssm_a", []uint64{uint64(cfg.SSMTimeStepRank)}, f32Bytes([]float32{-0.001}))
			addTensor(b, prefix+"ssm_norm.weight", []uint64{uint64(cfg.SSMStateSize)}, ones(cfg.SSMStateSize))
		} else {
			qDim := cfg.HeadCount * cfg.HeadDim * 2
			kvDim := cfg.KVHeadCount * cfg.HeadDim
			oDim := cfg.HeadCount * cfg.HeadDim
			addTensor(b, prefix+"attn_q.weight", []uint64{uint64(hidden), uint64(qDim)}, makeMat(hidden, qDim, deterministic))
			addTensor(b, prefix+"attn_k.weight", []uint64{uint64(hidden), uint64(kvDim)}, makeMat(hidden, kvDim, deterministic))
			addTensor(b, prefix+"attn_v.weight", []uint64{uint64(hidden), uint64(kvDim)}, makeMat(hidden, kvDim, deterministic))
			addTensor(b, prefix+"attn_output.weight", []uint64{uint64(oDim), uint64(hidden)}, makeMat(oDim, hidden, deterministic))
			addTensor(b, prefix+"attn_q_norm.weight", []uint64{uint64(cfg.HeadDim)}, ones(cfg.HeadDim))
			addTensor(b, prefix+"attn_k_norm.weight", []uint64{uint64(cfg.HeadDim)}, ones(cfg.HeadDim))
		}
		addTensor(b, prefix+"ffn_gate.weight", []uint64{uint64(hidden), uint64(cfg.FFNSize)}, makeMat(hidden, cfg.FFNSize, deterministic))
		addTensor(b, prefix+"ffn_up.weight", []uint64{uint64(hidden), uint64(cfg.FFNSize)}, makeMat(hidden, cfg.FFNSize, deterministic))
		addTensor(b, prefix+"ffn_down.weight", []uint64{uint64(cfg.FFNSize), uint64(hidden)}, makeMat(cfg.FFNSize, hidden, deterministic))
	}

	var buf bytes.Buffer
	buf.WriteString("GGUF")
	encU32(&buf, 3)
	encU64(&buf, uint64(len(b.tensors)))
	encU64(&buf, uint64(len(b.metadata)))
	for _, kv := range b.metadata {
		encStr(&buf, kv.key)
		kv.enc(&buf)
	}
	offsets := make([]uint64, len(b.tensors))
	off := uint64(0)
	const align = uint64(32)
	for i, t := range b.tensors {
		offsets[i] = off
		off = (off + uint64(len(t.bytes)) + align - 1) / align * align
	}
	for i, t := range b.tensors {
		encStr(&buf, t.name)
		encU32(&buf, uint32(len(t.dims)))
		for _, d := range t.dims {
			encU64(&buf, d)
		}
		encU32(&buf, uint32(tensor.F32))
		encU64(&buf, offsets[i])
	}
	for uint64(buf.Len())%align != 0 {
		buf.WriteByte(0)
	}
	written := uint64(0)
	for i, t := range b.tensors {
		for written < offsets[i] {
			buf.WriteByte(0)
			written++
		}
		buf.Write(t.bytes)
		written += uint64(len(t.bytes))
	}
	if err := os.WriteFile(path, buf.Bytes(), 0644); err != nil {
		if tb != nil {
			tb.Fatalf("write tiny gguf: %v", err)
		}
		panic(err)
	}
	return cfg
}

// OpenTiny loads the synthetic tiny GGUF and returns reader/model/tokenizer.
func OpenTiny(tb testing.TB, path string) (*gguf.Reader, *qwen35.Model, *tokenizer.Tokenizer) {
	tb.Helper()
	r, err := gguf.Open(path)
	if err != nil {
		tb.Fatalf("open tiny gguf: %v", err)
	}
	tb.Cleanup(func() { _ = r.Close() })
	tok, err := tokenizer.NewFromGGUF(r)
	if err != nil {
		tb.Fatalf("tiny tokenizer: %v", err)
	}
	model, err := qwen35.Load(r)
	if err != nil {
		tb.Fatalf("tiny model: %v", err)
	}
	return r, model, tok
}
