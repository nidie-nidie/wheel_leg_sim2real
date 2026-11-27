#include "h723_ai.h"
#include <math.h>
#include <string.h>

/* 只能使用ST真正生成的legacy接口；缺文件时编译失败，不提供替代推理。 */
#if H723_BUILD_FAMILY == 0
#include "fudan_recovery.h"
#include "fudan_recovery_data.h"
#include "fudan_walking.h"
#include "fudan_walking_data.h"
#define REC(name) ai_fudan_recovery_##name
#define WALK(name) ai_fudan_walking_##name
#define REC_ARENA AI_FUDAN_RECOVERY_DATA_ACTIVATIONS_SIZE
#define WALK_ARENA AI_FUDAN_WALKING_DATA_ACTIVATIONS_SIZE
_Static_assert(AI_FUDAN_RECOVERY_IN_1_SIZE==110 && AI_FUDAN_RECOVERY_OUT_1_SIZE==6,"recovery shape");
_Static_assert(AI_FUDAN_WALKING_IN_1_SIZE==125 && AI_FUDAN_WALKING_OUT_1_SIZE==6,"walking shape");
#elif H723_BUILD_FAMILY == 1
#include "scut_recovery.h"
#include "scut_recovery_data.h"
#include "scut_walking.h"
#include "scut_walking_data.h"
#define REC(name) ai_scut_recovery_##name
#define WALK(name) ai_scut_walking_##name
#define REC_ARENA AI_SCUT_RECOVERY_DATA_ACTIVATIONS_SIZE
#define WALK_ARENA AI_SCUT_WALKING_DATA_ACTIVATIONS_SIZE
_Static_assert(AI_SCUT_RECOVERY_IN_1_SIZE==110 && AI_SCUT_RECOVERY_OUT_1_SIZE==6,"recovery shape");
_Static_assert(AI_SCUT_WALKING_IN_1_SIZE==125 && AI_SCUT_WALKING_OUT_1_SIZE==6,"walking shape");
#else
#error Select one valid H723_BUILD_FAMILY
#endif

static ai_handle recovery_network=AI_HANDLE_NULL,walking_network=AI_HANDLE_NULL;
/* 两个独立arena避免未验证的运行库共享假设；实际尺寸取生成头，map超限即失败。 */
_Alignas(32) static ai_u8 recovery_arena[REC_ARENA];
_Alignas(32) static ai_u8 walking_arena[WALK_ARENA];
_Alignas(32) static ai_float recovery_input[110],walking_input[125],recovery_output[6],walking_output[6];
static bool initialized;

H723Result H723_AI_Init(void)
{
    if(initialized) return H723_INVALID;
    const ai_handle ra[]={AI_HANDLE_PTR(recovery_arena)},wa[]={AI_HANDLE_PTR(walking_arena)};
    ai_error error=REC(create_and_init)(&recovery_network,ra,NULL);
    if(error.type!=AI_ERROR_NONE) return H723_IO_ERROR;
    error=WALK(create_and_init)(&walking_network,wa,NULL);
    if(error.type!=AI_ERROR_NONE) return H723_IO_ERROR;
    initialized=true;return H723_OK;
}

H723Result H723_AI_Run(const float recovery[110],const float walking[125],float ra[6],float wa[6])
{
    if(!initialized || !recovery || !walking || !ra || !wa) return H723_INVALID;
    for(unsigned i=0;i<110;i++) if(!isfinite(recovery[i])) return H723_NONFINITE;
    for(unsigned i=0;i<125;i++) if(!isfinite(walking[i])) return H723_NONFINITE;
    ai_u16 ri_count=0,ro_count=0,wi_count=0,wo_count=0;
    ai_buffer *ri=REC(inputs_get)(recovery_network,&ri_count),*ro=REC(outputs_get)(recovery_network,&ro_count);
    ai_buffer *wi=WALK(inputs_get)(walking_network,&wi_count),*wo=WALK(outputs_get)(walking_network,&wo_count);
    if(!ri || !ro || !wi || !wo || ri_count!=1 || ro_count!=1 || wi_count!=1 || wo_count!=1) return H723_INVALID;
    memcpy(recovery_input,recovery,sizeof(recovery_input));memcpy(walking_input,walking,sizeof(walking_input));
    ri[0].data=AI_HANDLE_PTR(recovery_input);ro[0].data=AI_HANDLE_PTR(recovery_output);
    wi[0].data=AI_HANDLE_PTR(walking_input);wo[0].data=AI_HANDLE_PTR(walking_output);
    if(REC(run)(recovery_network,ri,ro)!=1 || WALK(run)(walking_network,wi,wo)!=1) return H723_IO_ERROR;
    for(unsigned i=0;i<6;i++) if(!isfinite(recovery_output[i]) || !isfinite(walking_output[i])) return H723_NONFINITE;
    memcpy(ra,recovery_output,sizeof(recovery_output));memcpy(wa,walking_output,sizeof(walking_output));return H723_OK;
}
