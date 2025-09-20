import ir2vec
import tempfile
import os

def save_ir_code_to_temp_file(ir_code):
    # Create a temporary file to store the LLVM IR code
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.ll', delete=False) as temp_file:
        temp_file_path = temp_file.name
        temp_file.write(ir_code)

    return temp_file_path

def get_ir2vec_fa_obs(ir_code):
    # Save the LLVM IR code to a temporary file
    temp_file_path = save_ir_code_to_temp_file(ir_code)

    try:
        # Call i2v.generateEmbeddings with the temporary file path
        # emb = i2v.generateEmbeddings(temp_file_path, "fa", "p")
        emb = ir2vec.initEmbedding(temp_file_path, "fa", "p")

        # Process the embeddings as needed
        program_dict = {index: value for index, value in enumerate(emb.getProgramVector())}
        # max_key = max(program_dict, key=program_dict.get)
        # max_value = program_dict[max_key]

        # result_dict = {key: (value / max_value) for key, value in program_dict.items() if key != max_key}
        return program_dict
    finally:
        # Cleanup: Remove the temporary file
        os.remove(temp_file_path)

import multiprocessing

def _get_ir2vec_worker(ir_code, return_dict):
    try:
        emb = ir2vec.initEmbedding(ir_code, "fa", "p")
        if emb is None:
            return_dict["result"] = [0.0]
            return
        program_vector = emb.getProgramVector()
        if program_vector is None or not program_vector:
            return_dict["result"] = [0.0]
        else:
            return_dict["result"] = program_vector
    except Exception as e:
        print(f"Exception in subprocess: {e}")
        return_dict["result"] = [0.0]

def get_ir2vec_sym_obs(ir_code):
    default_error_return = [0.0]
    if not ir_code or not isinstance(ir_code, str):
        return default_error_return

    manager = multiprocessing.Manager()
    return_dict = manager.dict()
    p = multiprocessing.Process(target=_get_ir2vec_worker, args=(ir_code, return_dict))
    p.start()
    p.join(timeout=5)  # Optional timeout to prevent hanging forever

    if p.exitcode != 0:
        print(f"Subprocess crashed with exit code {p.exitcode}")
        return default_error_return

    return return_dict.get("result", default_error_return)