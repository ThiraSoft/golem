package speech

import (
	"regexp"
	"strings"
)

// Pocket TTS reads text through a SentencePiece of 4000 tokens. A character
// outside it is cut into raw UTF-8 bytes, sequences the model never saw
// cleanly in training: it garbles the syllable or swallows the word. The gap
// is wide in French. CleanFrench, ported from gladyss, brings those
// characters back into the vocabulary; its spoken words for symbols are
// French, so it runs on the French models only. CleanBasic is the part that
// holds in any language.

// sentinel marks a space born of the cleanup, as opposed to one of the text.
// It vanishes before punctuation and becomes a plain space elsewhere. A NUL
// cannot come from the text: it is removed from the input first.
const sentinel = "\x00"

// dropEmoji removes pictograms, which no voice reads.
func dropEmoji(r rune) rune {
	if r >= 0x1F000 || (r >= 0x2600 && r <= 0x27BF) || r == 0xFE0F || r == 0x200D {
		return -1
	}
	return r
}

// replacements, in order: at one position strings.Replacer keeps the first
// pair that matches, hence "n°" before "°". Apostrophes are removed and the
// two halves joined ("l'entrée" reads the same as "lentrée"); accented
// capitals are lowered; letters outside the vocabulary are transliterated;
// unspoken punctuation is erased behind a sentinel; symbols with one reading
// are said in French words; odd spaces become plain ones.
var replacements = strings.NewReplacer(
	"'", "", "’", "", "‘", "", "‛", "", "ʼ", "", "ʹ", "", "′", "", "´", "", "`", "", "＇", "",

	"À", "à", "Â", "â", "Ä", "ä", "É", "é", "È", "è", "Ê", "ê",
	"Ô", "ô", "Ö", "ö", "Ç", "ç",

	"Ë", "E", "Î", "I", "Ï", "I", "Ù", "U", "Û", "U", "Ü", "U", "Ÿ", "Y",
	"ë", "e", "î", "i", "ï", "i", "ù", "u", "û", "u", "ü", "u", "ÿ", "y",
	"Œ", "Oe", "Æ", "Ae", "œ", "oe", "æ", "ae",

	"…", "...",

	"«", sentinel, "»", sentinel, "“", sentinel, "”", sentinel, "„", sentinel, "‟", sentinel,
	"(", sentinel, ")", sentinel, "[", sentinel, "]", sentinel, "{", sentinel, "}", sentinel,
	"•", sentinel, "·", sentinel, "†", sentinel, "‡", sentinel, "¶", sentinel,
	"©", sentinel, "®", sentinel, "™", sentinel,
	"/", sentinel, "\\", sentinel, "|", sentinel, "~", sentinel, "^", sentinel,
	"<", sentinel, ">", sentinel, "#", sentinel,
	"*", sentinel, "_", sentinel,

	"n°", "numéro"+sentinel, "N°", "numéro"+sentinel,
	"°C", sentinel+"degrés Celsius", "°F", sentinel+"degrés Fahrenheit",
	"°", sentinel+"degrés"+sentinel,
	"€", sentinel+"euros"+sentinel, "£", sentinel+"livres"+sentinel,
	"¥", sentinel+"yens"+sentinel, "§", sentinel+"paragraphe"+sentinel,
	"×", sentinel+"fois"+sentinel, "÷", sentinel+"divisé par"+sentinel,
	"±", sentinel+"plus ou moins"+sentinel, "≠", sentinel+"différent de"+sentinel,
	"≈", sentinel+"environ"+sentinel, "≤", sentinel+"inférieur ou égal à"+sentinel,
	"≥", sentinel+"supérieur ou égal à"+sentinel, "+", sentinel+"plus"+sentinel,
	"=", sentinel+"égale"+sentinel, "@", sentinel+"arobase"+sentinel,

	" ", " ", " ", " ", " ", " ", " ", " ", " ", " ", " ", " ",
	"​", "",
)

var (
	// Newlines are spared: the engine splits sentences on them.
	horizontalSpaces = regexp.MustCompile(`[^\S\n]+`)
	lineEdgeSpaces   = regexp.MustCompile(`(?m)^ +| +$`)

	// A sentinel touching punctuation goes, with the space the erased
	// character left; elsewhere it separates two words.
	uselessSentinel   = regexp.MustCompile("[^\\S\n]*\x00+[^\\S\n]*([,.;:!?])")
	remainingSentinel = regexp.MustCompile("\x00+")
)

// CleanFrench rewrites text into what the French model's tokenizer reads.
// Nothing audible is lost: what is removed is not pronounced, the rest is
// transliterated or said in words.
func CleanFrench(text string) string {
	text = strings.ReplaceAll(text, sentinel, "")
	text = strings.Map(dropEmoji, text)
	text = replacements.Replace(text)
	text = uselessSentinel.ReplaceAllString(text, "$1")
	text = remainingSentinel.ReplaceAllString(text, " ")
	return tidySpaces(text)
}

var basic = strings.NewReplacer(
	"’", "'", "‘", "'", "‛", "'", "ʼ", "'", "＇", "'",
	"“", `"`, "”", `"`, "„", `"`, "‟", `"`, "«", `"`, "»", `"`,
	"–", "-", "—", "-", "―", "-",
	"…", "...",
	"\u00a0", " ", "\u202f", " ", "\u2009", " ", "\u2002", " ", "\u2003", " ", "\u2007", " ",
	"\u200b", "",
)

// CleanBasic is the language-free part of the cleanup: emoji dropped,
// typographic quotes, dashes and odd spaces brought to ASCII.
func CleanBasic(text string) string {
	text = strings.Map(dropEmoji, text)
	text = basic.Replace(text)
	return tidySpaces(text)
}

func tidySpaces(text string) string {
	text = horizontalSpaces.ReplaceAllString(text, " ")
	text = lineEdgeSpaces.ReplaceAllString(text, "")
	return strings.TrimSpace(text)
}
