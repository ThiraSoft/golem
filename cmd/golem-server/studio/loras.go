package studio

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// LoRAFile is a LoRA the image and video families can be given by name.
type LoRAFile struct {
	Name string `json:"name"`
	Size int64  `json:"size"`
}

// ListLoRAs lists the .safetensors directly in <root>/models/loras, where
// Krea 2 and Wan look a LoRA's name up; links are followed, and a missing
// directory is no LoRA.
func ListLoRAs(root string) ([]LoRAFile, error) {
	dir := filepath.Join(root, "models", "loras")
	ents, err := os.ReadDir(dir)
	if errors.Is(err, fs.ErrNotExist) {
		return []LoRAFile{}, nil
	}
	if err != nil {
		return nil, err
	}
	out := []LoRAFile{}
	for _, e := range ents {
		if !strings.HasSuffix(e.Name(), ".safetensors") {
			continue
		}
		st, err := os.Stat(filepath.Join(dir, e.Name()))
		if err != nil || !st.Mode().IsRegular() {
			continue
		}
		out = append(out, LoRAFile{Name: e.Name(), Size: st.Size()})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}
