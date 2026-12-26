//go:build !cgo

package roleplay

import (
	"encoding/binary"
	"math"
)

func Devices() (bool, bool) { return false, false }
func scalar(i int) float32  { return math.Float32frombits(binary.LittleEndian.Uint32(weights[i:])) }
func Logits(tokens [12]uint16, out []float32) bool {
	if len(out) < 1 || len(out) > 1280 || len(weights) < 8 || string(weights[:4]) != "ESR2" {
		return false
	}
	h := int(binary.LittleEndian.Uint32(weights[4:8]))
	if h < 16 || h > 3072 || h%16 != 0 || len(weights) != 8+1280*132+h*(1536+8)+h*(h+8)+1280*(h+8) {
		return false
	}
	var x [3072]float32
	p := 8 + 1280*4
	for i, t := range tokens {
		if t >= 1280 {
			return false
		}
		s := scalar(8 + int(t)*4)
		for j := 0; j < 128; j++ {
			x[i*128+j] = s * float32(int8(weights[p+int(t)*128+j]))
		}
	}
	p += 1280 * 128
	var q [3072]int8
	for layer, d := range [][3]int{{1536, h, h}, {h, h, h}, {h, 1280, len(out)}} {
		n, rows, take := d[0], d[1], d[2]
		peak := float32(1e-10)
		for _, a := range x[:n] {
			peak = max(peak, a, -a)
		}
		s := peak / 127
		for i, a := range x[:n] {
			q[i] = int8(math.RoundToEven(float64(a / s)))
		}
		base := p + 4*rows
		for i := 0; i < take; i++ {
			var acc int32
			for j, b := range weights[base+i*n : base+(i+1)*n] {
				acc += int32(q[j]) * int32(int8(b))
			}
			x[i] = float32(acc)*s*scalar(p+i*4) + scalar(base+rows*n+i*4)
			if layer < 2 {
				x[i] = max(x[i], 0)
			}
		}
		p = base + rows*n + rows*4
	}
	copy(out, x[:])
	return true
}
