// Package kernels carries the precompiled gfx906 code objects. Build them with build.sh;
// nothing is compiled or JIT-generated at run time.
package kernels

import _ "embed"

//go:embed inkling/libinkling.co
var Inkling []byte

//go:embed inkling/libinkling_prefill.co
var InklingPrefill []byte

//go:embed blit.co
var Blit []byte

//go:embed qwen4/target.co
var Qwen4 []byte

//go:embed qwen4/target_gws.co
var Qwen4GWS []byte

//go:embed qwen4/gdn_projection.co
var Qwen4Projection []byte

//go:embed qwen4/verify2.co
var Qwen4Verify2 []byte

//go:embed qwen4/verify4.co
var Qwen4Verify4 []byte

//go:embed qwen4/verify8.co
var Qwen4Verify8 []byte

//go:embed qwen4/verify2_gws.co
var Qwen4Verify2GWS []byte

//go:embed qwen4/verify4_gws.co
var Qwen4Verify4GWS []byte

//go:embed qwen4/verify8_gws.co
var Qwen4Verify8GWS []byte

//go:embed qwen4/layer.def
var Qwen4LayerFields string

//go:embed qwen4/draft.def
var Qwen4DraftFields string
