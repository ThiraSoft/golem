//go:build !linux

package main

import "os"

func imageModelCached(*os.File, int64) bool { return false }
