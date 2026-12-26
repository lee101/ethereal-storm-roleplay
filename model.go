// Package roleplay runs the Ethereal Storm decision and next-token model offline.
package roleplay

import _ "embed"

//go:embed storm.bin
var weights []byte

type Context struct {
	Intent, Bond, Temper, Turn, Last, Chapter, Wick, Ears, Crystals, Trade, Heard, Die uint8
}

const (
	Listen = iota
	Joke
	Pry
	Ask
	Barter
	Charm
	Push
)
const (
	Rumor = iota
	Jest
	Confidence
	Refusal
	Wick
	Ears
	Firm
	Small
	Fair
	Generous
	Offended
)

// Decide chooses a legal response for this turn. No state is retained by the model.
func Decide(c Context) int {
	fields := [12]uint8{c.Intent, c.Bond, c.Temper, c.Turn, c.Last, c.Chapter, c.Wick, c.Ears, c.Crystals, c.Trade, c.Heard, c.Die}
	var tokens [12]uint16
	for i, n := range [...]uint8{7, 5, 4, 4, 12, 6, 3, 3, 4, 3, 2, 6} {
		tokens[i] = uint16(16 + 12*i + int(min(fields[i], n-1)))
	}
	var scores [11]float32
	best, end := Rumor, Firm
	if c.Intent >= Ask {
		best, end = Firm, 11
	}
	if !Logits(tokens, scores[:]) {
		return best
	}
	for i := best + 1; i < end; i++ {
		if i == Wick && c.Wick == 0 || i == Ears && c.Ears == 0 || i == Confidence && c.Heard == 0 {
			continue
		}
		if scores[i] > scores[best] {
			best = i
		}
	}
	return best
}
