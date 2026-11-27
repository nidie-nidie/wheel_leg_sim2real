#include "h723_protocol.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned checks;
#define CHECK(x) do { ++checks; if(!(x)) { \
    fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x); exit(1); } } while(0)

static H723NativeMotorCommand command(H723AxisId axis)
{
    H723NativeMotorCommand c={0};c.axis=axis;
    c.mode=(unsigned)axis<H723_LEG_COUNT?H723_DM_MIT:H723_LK_A2_VELOCITY;
    return c;
}

static void rejected(H723NativeMotorCommand *c,H723Result expected)
{
    H723QuantizationEvidence out,before;
    memset(&out,0xa5,sizeof(out));memcpy(&before,&out,sizeof(out));
    CHECK(h723_protocol_validate_motor_command(c,&H723_PROTOCOL_DEV)==expected);
    CHECK(h723_protocol_encode_motor(c,&H723_PROTOCOL_DEV,&out)==expected);
    CHECK(memcmp(&out,&before,sizeof(out))==0);
}

static void accepted(H723NativeMotorCommand *c)
{
    H723QuantizationEvidence out;
    CHECK(h723_protocol_validate_motor_command(c,&H723_PROTOCOL_DEV)==H723_OK);
    CHECK(h723_protocol_encode_motor(c,&H723_PROTOCOL_DEV,&out)==H723_OK);
    CHECK(out.wire.standard_id==H723_COMMAND_IDS[c->axis] && out.wire.dlc==8);
}

static void test_command_ranges(void)
{
    for(unsigned axis=0;axis<H723_LEG_COUNT;axis++) {
        H723NativeMotorCommand c=command((H723AxisId)axis);
        const float bound[5]={12.5f,45.f,54.f,500.f,5.f};
        float *fields[5]={&c.q_protocol_target_rad,&c.dq_protocol_target_rad_s,
            &c.torque_protocol_ff_nm,&c.kp_protocol_nm_per_rad,&c.kd_protocol_nm_s_per_rad};
        accepted(&c);
        for(unsigned field=0;field<5;field++) {
            float lo=field<3?-bound[field]:0.f;
            *fields[field]=bound[field];accepted(&c);
            *fields[field]=nextafterf(bound[field],INFINITY);rejected(&c,H723_OUT_OF_RANGE);
            *fields[field]=lo;accepted(&c);
            *fields[field]=nextafterf(lo,-INFINITY);rejected(&c,H723_OUT_OF_RANGE);
            *fields[field]=NAN;rejected(&c,H723_NONFINITE);
            *fields[field]=INFINITY;rejected(&c,H723_NONFINITE);
            *fields[field]=0.f;
        }
        c.mode=H723_LK_A1_TORQUE;rejected(&c,H723_UNSUPPORTED);
    }
    for(unsigned axis=H723_LEG_COUNT;axis<H723_AXIS_COUNT;axis++) {
        H723NativeMotorCommand c=command((H723AxisId)axis);
        /* Protocol-only numeric range exercise; no motor command is sent. */
        for(int k=-300;k<=300;k++) {
            c.dq_protocol_target_rad_s=(float)k;accepted(&c);
        }
        c.dq_protocol_target_rad_s=1.e10f;rejected(&c,H723_OUT_OF_RANGE);
        c.dq_protocol_target_rad_s=-1.e10f;rejected(&c,H723_OUT_OF_RANGE);
        c.dq_protocol_target_rad_s=NAN;rejected(&c,H723_NONFINITE);
        c.dq_protocol_target_rad_s=0.f;c.mode=H723_LK_A1_TORQUE;
        c.torque_protocol_ff_nm=2.42f;accepted(&c);
        c.torque_protocol_ff_nm=-2.42f;accepted(&c);
        c.torque_protocol_ff_nm=6.f;rejected(&c,H723_OUT_OF_RANGE);
        c.torque_protocol_ff_nm=-6.f;rejected(&c,H723_OUT_OF_RANGE);
        c.torque_protocol_ff_nm=0.f;c.mode=H723_DM_MIT;
        rejected(&c,H723_UNSUPPORTED);
    }
    H723NativeMotorCommand c=command((H723AxisId)H723_AXIS_COUNT);
    rejected(&c,H723_INVALID);
}

static void test_feedback_identity(void)
{
    H723CanFrame f={0};H723NativeMotorFeedback out,before;
    memset(&out,0x5a,sizeof(out));memcpy(&before,&out,sizeof(out));
    f.dlc=8;f.standard_id=0x12;f.data[0]=0x82;
    CHECK(h723_protocol_decode_motor(&f,100,9,&out)==H723_OK);
    CHECK(out.axis==H723_AXIS_JIO && out.raw_status==8 && out.rx_us==100 && out.rx_seq==9);
    memcpy(&before,&out,sizeof(out));
    f.data[0]=0x81;
    CHECK(h723_protocol_decode_motor(&f,200,10,&out)==H723_INVALID);
    CHECK(memcmp(&before,&out,sizeof(out))==0);
    f.data[0]=2;
    for(unsigned dlc=0;dlc<8;dlc++) {
        f.dlc=(uint8_t)dlc;
        CHECK(h723_protocol_decode_motor(&f,200,10,&out)==H723_INVALID);
        CHECK(memcmp(&before,&out,sizeof(out))==0);
    }
    f.dlc=8;f.standard_id=0x144;f.data[0]=0xa2;
    f.data[2]=0xff;f.data[3]=0xff;f.data[4]=0xff;f.data[5]=0xff;
    f.data[6]=0x34;f.data[7]=0x81;
    CHECK(h723_protocol_decode_motor(&f,300,11,&out)==H723_OK);
    CHECK(out.axis==H723_AXIS_LEFT_WHEEL && out.current_reported_a<0.f && out.dq_protocol_rad_s<0.f);
    CHECK(out.q_protocol_rad>0.f && out.q_protocol_rad<.1f);
    CHECK((out.fields_valid_mask&H723_FEEDBACK_TORQUE_REPORTED)==0);
    memcpy(&before,&out,sizeof(out));
    const uint8_t ack[]={0x80,0x81,0x88,0x00};
    for(unsigned i=0;i<sizeof(ack);i++) {
        f.data[0]=ack[i];
        CHECK(h723_protocol_decode_motor(&f,400,12,&out)==H723_UNSUPPORTED);
        CHECK(memcmp(&before,&out,sizeof(out))==0);
    }
    f.standard_id=0x7ff;f.data[0]=0xa1;
    CHECK(h723_protocol_decode_motor(&f,400,12,&out)==H723_UNSUPPORTED);
    f.standard_id=0x800;
    CHECK(h723_protocol_decode_motor(&f,400,12,&out)==H723_INVALID);
}

static void test_source_target_saturation(void)
{
    H723QuantizationEvidence out,before;
    for(unsigned axis=0;axis<4;axis++) {
        H723NativeMotorCommand c=command((H723AxisId)axis);
        c.kp_protocol_nm_per_rad=20.f;c.kd_protocol_nm_s_per_rad=.6f;
        c.q_protocol_target_rad=15.f;
        CHECK(h723_protocol_validate_motor_command(&c,&H723_PROTOCOL_DEV)==H723_OUT_OF_RANGE);
        CHECK(h723_protocol_encode_source_target(&c,&H723_PROTOCOL_DEV,&out)==H723_OK);
        CHECK(out.encoded_codes[0]==65535 && out.wire.data[0]==255 && out.wire.data[1]==255);
        CHECK(out.clipped_fields_mask==H723_QUANT_POSITION && out.represented_q_rad==12.5f);
        c.q_protocol_target_rad=-FLT_MAX;
        CHECK(h723_protocol_encode_source_target(&c,&H723_PROTOCOL_DEV,&out)==H723_OK);
        CHECK(out.encoded_codes[0]==0 && out.represented_q_rad==-12.5f);
        c.q_protocol_target_rad=nextafterf(12.5f,-INFINITY);
        CHECK(h723_protocol_encode_source_target(&c,&H723_PROTOCOL_DEV,&out)==H723_OK);
        CHECK(out.clipped_fields_mask==0);
        memcpy(&before,&out,sizeof(out));c.kp_protocol_nm_per_rad=-1.f;
        CHECK(h723_protocol_encode_source_target(&c,&H723_PROTOCOL_DEV,&out)==H723_OUT_OF_RANGE);
        CHECK(memcmp(&before,&out,sizeof(out))==0);
        c.kp_protocol_nm_per_rad=20.f;c.q_protocol_target_rad=NAN;
        CHECK(h723_protocol_encode_source_target(&c,&H723_PROTOCOL_DEV,&out)==H723_NONFINITE);
        CHECK(memcmp(&before,&out,sizeof(out))==0);
    }
    for(unsigned axis=4;axis<6;axis++) {
        H723NativeMotorCommand c=command((H723AxisId)axis);
        c.dq_protocol_target_rad_s=FLT_MAX;
        CHECK(h723_protocol_encode_source_target(&c,&H723_PROTOCOL_DEV,&out)==H723_OK);
        CHECK(out.encoded_codes[1]==0x7fffffffu && out.wire.data[7]==0x7f);
        CHECK(out.clipped_fields_mask==H723_QUANT_VELOCITY);
        c.dq_protocol_target_rad_s=-FLT_MAX;
        CHECK(h723_protocol_encode_source_target(&c,&H723_PROTOCOL_DEV,&out)==H723_OK);
        CHECK(out.encoded_codes[1]==0x80000000u && out.wire.data[7]==0x80);
        CHECK(out.clipped_fields_mask==H723_QUANT_VELOCITY);
        c.dq_protocol_target_rad_s=123.f;
        CHECK(h723_protocol_encode_source_target(&c,&H723_PROTOCOL_DEV,&out)==H723_OK);
        CHECK(out.clipped_fields_mask==0 && out.represented_dq_rad_s>122.99f);
        memcpy(&before,&out,sizeof(out));c.dq_protocol_target_rad_s=INFINITY;
        CHECK(h723_protocol_encode_source_target(&c,&H723_PROTOCOL_DEV,&out)==H723_NONFINITE);
        CHECK(memcmp(&before,&out,sizeof(out))==0);
    }
}

int main(void)
{
    test_command_ranges();test_feedback_identity();test_source_target_saturation();
    printf("PASS %u production protocol assertions; no HAL fake, no hardware I/O\n",checks);
    return 0;
}
