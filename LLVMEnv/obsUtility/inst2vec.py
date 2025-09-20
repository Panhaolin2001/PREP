from .Inst2vec.encoder import Inst2vecEncoder
import numpy

def get_inst2vec_embedding(ir : str):
    program_dict = {index: value for index, value in 
                    enumerate(numpy.mean(Inst2vecEncoder().
                                         embed(Inst2vecEncoder().
                                               encode(Inst2vecEncoder().
                                                      preprocess(ir))), axis=0))}
    return program_dict

def get_inst2vec_embdeeding_soleinst(ir : str):
    if len(ir) == 0:
        return [[0.] * 200] 
    soleinst_embedding = Inst2vecEncoder().embed(Inst2vecEncoder().encode(Inst2vecEncoder().preprocess(ir)))
    return soleinst_embedding
