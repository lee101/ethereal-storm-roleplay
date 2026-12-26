//go:build cgo

package roleplay

/*
#cgo CFLAGS: -O3
#cgo linux LDFLAGS: -ldl
#cgo noescape esr_logits
#cgo nocallback esr_logits
#include "storm.h"
*/
import "C"
import "unsafe"

func Devices() (cuda, rocm bool) {
	d := C.esr_devices()
	return d&1 != 0, d&2 != 0
}

// Logits writes the first len(out) logits. Use 1280 for next-token decoding.
func Logits(tokens [12]uint16, out []float32) bool {
	if len(out) < 1 || len(out) > 1280 {
		return false
	}
	return C.esr_logits(unsafe.Pointer(&weights[0]), C.size_t(len(weights)), (*C.uint16_t)(&tokens[0]), (*C.float)(&out[0]), C.int(len(out))) == 0
}
