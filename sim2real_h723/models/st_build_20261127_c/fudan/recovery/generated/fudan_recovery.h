/**
  ******************************************************************************
  * @file    fudan_recovery.h
  * @author  AST Embedded Analytics Research Platform
  * @date    2026-11-27T11:35:10+0800
  * @brief   AI Tool Automatic Code Generator for Embedded NN computing
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  ******************************************************************************
  */
#ifndef AI_FUDAN_RECOVERY_H
#define AI_FUDAN_RECOVERY_H

#include "fudan_recovery_config.h"
#include "ai_platform.h"

/******************************************************************************/
#define AI_FUDAN_RECOVERY_MODEL_NAME          "fudan_recovery"
#define AI_FUDAN_RECOVERY_ORIGIN_MODEL_NAME   "network"

/******************************************************************************/
#define AI_FUDAN_RECOVERY_ACTIVATIONS_ALIGNMENT   (4)
#define AI_FUDAN_RECOVERY_INPUTS_IN_ACTIVATIONS   (4)
#define AI_FUDAN_RECOVERY_OUTPUTS_IN_ACTIVATIONS  (4)

/******************************************************************************/
#define AI_FUDAN_RECOVERY_IN_NUM        (1)

AI_DEPRECATED
#define AI_FUDAN_RECOVERY_IN \
  ai_fudan_recovery_inputs_get(AI_HANDLE_NULL, NULL)

#define AI_FUDAN_RECOVERY_IN_SIZE { \
  AI_FUDAN_RECOVERY_IN_1_SIZE, \
}
#define AI_FUDAN_RECOVERY_IN_SIZE_BYTES { \
  AI_FUDAN_RECOVERY_IN_1_SIZE_BYTES, \
}
#define AI_FUDAN_RECOVERY_IN_1_FORMAT      (AI_BUFFER_FORMAT_FLOAT)
#define AI_FUDAN_RECOVERY_IN_1_CHANNEL     (110)
#define AI_FUDAN_RECOVERY_IN_1_SIZE        (110)
#define AI_FUDAN_RECOVERY_IN_1_SIZE_BYTES  (440)

/******************************************************************************/
#define AI_FUDAN_RECOVERY_OUT_NUM       (1)

AI_DEPRECATED
#define AI_FUDAN_RECOVERY_OUT \
  ai_fudan_recovery_outputs_get(AI_HANDLE_NULL, NULL)

#define AI_FUDAN_RECOVERY_OUT_SIZE { \
  AI_FUDAN_RECOVERY_OUT_1_SIZE, \
}
#define AI_FUDAN_RECOVERY_OUT_SIZE_BYTES { \
  AI_FUDAN_RECOVERY_OUT_1_SIZE_BYTES, \
}
#define AI_FUDAN_RECOVERY_OUT_1_FORMAT      (AI_BUFFER_FORMAT_FLOAT)
#define AI_FUDAN_RECOVERY_OUT_1_CHANNEL     (6)
#define AI_FUDAN_RECOVERY_OUT_1_SIZE        (6)
#define AI_FUDAN_RECOVERY_OUT_1_SIZE_BYTES  (24)

/******************************************************************************/
#define AI_FUDAN_RECOVERY_N_NODES (7)


AI_API_DECLARE_BEGIN

/*!
 * @defgroup fudan_recovery
 * @brief Public neural network APIs
 * @details This is the header for the network public APIs declarations
 * for interfacing a generated network model.
 * @details The public neural network APIs hide the structure of the network
 * and offer a set of interfaces to create, initialize, query, configure, 
 * run and destroy a network instance.
 * To handle this, an opaque handler to the network context is provided 
 * on creation.
 * The APIs are meant as stadard interfaces for the calling code; depending on
 * the supported platforms and the models, different implementations could be
 * available.
 */

/******************************************************************************/
/*! Public API Functions Declarations */

/*!
 * @brief Get network library info as a datastruct.
 * @ingroup fudan_recovery
 * @param[in] network: the handler to the network context
 * @param[out] report a pointer to the report struct where to
 * store network info. See @ref ai_network_report struct for details
 * @return a boolean reporting the exit status of the API
 */
AI_DEPRECATED
AI_API_ENTRY
ai_bool ai_fudan_recovery_get_info(
  ai_handle network, ai_network_report* report);



/*!
 * @brief Get network library report as a datastruct.
 * @ingroup fudan_recovery
 * @param[in] network: the handler to the network context
 * @param[out] report a pointer to the report struct where to
 * store network info. See @ref ai_network_report struct for details
 * @return a boolean reporting the exit status of the API
 */
AI_API_ENTRY
ai_bool ai_fudan_recovery_get_report(
  ai_handle network, ai_network_report* report);


/*!
 * @brief Get first network error code.
 * @ingroup fudan_recovery
 * @details Get an error code related to the 1st error generated during
 * network processing. The error code is structure containing an 
 * error type indicating the type of error with an associated error code
 * Note: after this call the error code is internally reset to AI_ERROR_NONE
 * @param network an opaque handle to the network context
 * @return an error type/code pair indicating both the error type and code
 * see @ref ai_error for struct definition
 */
AI_API_ENTRY
ai_error ai_fudan_recovery_get_error(ai_handle network);


/*!
 * @brief Create a neural network.
 * @ingroup fudan_recovery
 * @details Instantiate a network and returns an object to handle it;
 * @param network an opaque handle to the network context
 * @param network_config a pointer to the network configuration info coded as a 
 * buffer
 * @return an error code reporting the status of the API on exit
 */
AI_API_ENTRY
ai_error ai_fudan_recovery_create(
  ai_handle* network, const ai_buffer* network_config);


/*!
 * @brief Destroy a neural network and frees the allocated memory.
 * @ingroup fudan_recovery
 * @details Destroys the network and frees its memory. The network handle is returned;
 * if the handle is not NULL, the unloading has not been successful.
 * @param network an opaque handle to the network context
 * @return an object handle : AI_HANDLE_NULL if network was destroyed
 * correctly. The same input network handle if destroy failed.
 */
AI_API_ENTRY
ai_handle ai_fudan_recovery_destroy(ai_handle network);


/*!
 * @brief Initialize the data structures of the network.
 * @ingroup fudan_recovery
 * @details This API initialized the network after a successfull
 * @ref ai_fudan_recovery_create. Both the activations memory buffer 
 * and params (i.e. weights) need to be provided by caller application
 * 
 * @param network an opaque handle to the network context
 * @param params the parameters of the network (required). 
 * see @ref ai_network_params struct for details
 * @return true if the network was correctly initialized, false otherwise
 * in case of error the error type could be queried by 
 * using @ref ai_fudan_recovery_get_error
 */
AI_API_ENTRY
ai_bool ai_fudan_recovery_init(
  ai_handle network, const ai_network_params* params);


/*!
 * @brief Create and initialize a neural network (helper function)
 * @ingroup fudan_recovery
 * @details Helper function to instantiate and to initialize a network. It returns an object to handle it;
 * @param network an opaque handle to the network context
 * @param activations array of addresses of the activations buffers
 * @param weights array of addresses of the weights buffers
 * @return an error code reporting the status of the API on exit
 */
AI_API_ENTRY
ai_error ai_fudan_recovery_create_and_init(
  ai_handle* network, const ai_handle activations[], const ai_handle weights[]);


/*!
 * @brief Get network inputs array pointer as a ai_buffer array pointer.
 * @ingroup fudan_recovery
 * @param network an opaque handle to the network context
 * @param n_buffer optional parameter to return the number of outputs
 * @return a ai_buffer pointer to the inputs arrays
 */
AI_API_ENTRY
ai_buffer* ai_fudan_recovery_inputs_get(
  ai_handle network, ai_u16 *n_buffer);


/*!
 * @brief Get network outputs array pointer as a ai_buffer array pointer.
 * @ingroup fudan_recovery
 * @param network an opaque handle to the network context
 * @param n_buffer optional parameter to return the number of outputs
 * @return a ai_buffer pointer to the outputs arrays
 */
AI_API_ENTRY
ai_buffer* ai_fudan_recovery_outputs_get(
  ai_handle network, ai_u16 *n_buffer);


/*!
 * @brief Run the network and return the output
 * @ingroup fudan_recovery
 *
 * @details Runs the network on the inputs and returns the corresponding output.
 * The size of the input and output buffers is stored in this
 * header generated by the code generation tool. See AI_FUDAN_RECOVERY_*
 * defines into file @ref fudan_recovery.h for all network sizes defines
 *
 * @param network an opaque handle to the network context
 * @param[in] input buffer with the input data
 * @param[out] output buffer with the output data
 * @return the number of input batches processed (default 1) or <= 0 if it fails
 * in case of error the error type could be queried by 
 * using @ref ai_fudan_recovery_get_error
 */
AI_API_ENTRY
ai_i32 ai_fudan_recovery_run(
  ai_handle network, const ai_buffer* input, ai_buffer* output);


/*!
 * @brief Runs the network on the inputs.
 * @ingroup fudan_recovery
 *
 * @details Differently from @ref ai_network_run, no output is returned, e.g. for
 * temporal models with a fixed step size.
 *
 * @param network the network to be run
 * @param[in] input buffer with the input data
 * @return the number of input batches processed (usually 1) or <= 0 if it fails
 * in case of error the error type could be queried by 
 * using @ref ai_fudan_recovery_get_error
 */
AI_API_ENTRY
ai_i32 ai_fudan_recovery_forward(
  ai_handle network, const ai_buffer* input);

AI_API_DECLARE_END

#endif /* AI_FUDAN_RECOVERY_H */
