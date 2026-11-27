#ifndef H723_APP_H
#define H723_APP_H
#include <stdint.h>
#include <stddef.h>
#include "h723_types.h"
bool H723_AppRunning(void);
void H723_AppRemoteFrame(const H723RcFrame *);
bool H723_AppControlBatch(H723MotorBatch *);
void H723_ControlTask(void const *);
void H723_LogTask(void const *);
void H723_USB_Receive(const uint8_t *,size_t);
void H723_USB_TransmitComplete(void);
void H723_USB_Disconnected(void);
void H723_LOG_IO_IRQ(void);
#endif
