package studio

import (
	"net/http"
	"os"
	"path/filepath"
	"slices"
)

// faceAssetDir is where the face entry puts the demo's character and voice,
// under the models root.
const faceAssetDir = "tha3/demo"

// faceAssets are the files of faceAssetDir the page may fetch.
var faceAssets = []string{"morgane.png", "morgane_hd.png", "nyx.wav"}

// faceAssetHandler serves the demo's character and voice once the face entry
// has downloaded them; nothing else of the models root.
func faceAssetHandler(root string) http.HandlerFunc {
	return func(w http.ResponseWriter, req *http.Request) {
		name := req.PathValue("name")
		if !slices.Contains(faceAssets, name) {
			http.NotFound(w, req)
			return
		}
		path := filepath.Join(root, filepath.FromSlash(faceAssetDir), name)
		if _, err := os.Stat(path); err != nil {
			http.Error(w, name+" is not downloaded: download the face model (tha3) from the studio", http.StatusNotFound)
			return
		}
		if filepath.Ext(name) == ".wav" {
			w.Header().Set("Content-Type", "audio/wav")
		}
		w.Header().Set("Cache-Control", "max-age=86400")
		http.ServeFile(w, req, path)
	}
}
