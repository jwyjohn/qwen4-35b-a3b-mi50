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

//go:embed qwen4/verify1.co
var Qwen4Verify1 []byte

//go:embed qwen4/verify2.co
var Qwen4Verify2 []byte

//go:embed qwen4/verify3.co
var Qwen4Verify3 []byte

//go:embed qwen4/verify4.co
var Qwen4Verify4 []byte

//go:embed qwen4/verify5.co
var Qwen4Verify5 []byte

//go:embed qwen4/verify6.co
var Qwen4Verify6 []byte

//go:embed qwen4/verify7.co
var Qwen4Verify7 []byte

//go:embed qwen4/verify8.co
var Qwen4Verify8 []byte

//go:embed qwen4/verify1_gws.co
var Qwen4Verify1GWS []byte

//go:embed qwen4/verify2_gws.co
var Qwen4Verify2GWS []byte

//go:embed qwen4/verify3_gws.co
var Qwen4Verify3GWS []byte

//go:embed qwen4/verify4_gws.co
var Qwen4Verify4GWS []byte

//go:embed qwen4/verify5_gws.co
var Qwen4Verify5GWS []byte

//go:embed qwen4/verify6_gws.co
var Qwen4Verify6GWS []byte

//go:embed qwen4/verify7_gws.co
var Qwen4Verify7GWS []byte

//go:embed qwen4/verify8_gws.co
var Qwen4Verify8GWS []byte

//go:embed qwen4/layer.def
var Qwen4LayerFields string

//go:embed qwen4/draft.def
var Qwen4DraftFields string
