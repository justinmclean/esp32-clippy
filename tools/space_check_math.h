/* For tools/space_check: the float maths functions llm.h calls, as double-precision
 * functions rounded to float, which is what JavaScript's Math functions give space/clippy.js.
 * Float maths libraries (Apple's, the board's) can differ in the last bit, which the 8-bit
 * rounding can grow until a reply takes a different word. */
#include <math.h>
static inline float d_expf(float x) { return (float)exp((double)x); }
static inline float d_powf(float a, float b) { return (float)pow((double)a, (double)b); }
static inline float d_sinf(float x) { return (float)sin((double)x); }
static inline float d_cosf(float x) { return (float)cos((double)x); }
static inline float d_erff(float x) { return (float)erf((double)x); }
#define expf d_expf
#define powf d_powf
#define sinf d_sinf
#define cosf d_cosf
#define erff d_erff
