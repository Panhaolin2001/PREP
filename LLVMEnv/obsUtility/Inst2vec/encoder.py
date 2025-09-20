"""This module defines an API for processing LLVM-IR with inst2vec."""
import pickle
from typing import List

import numpy as np
from . import inst2vec_preprocess
import os


class Inst2vecEncoder:
    """An LLVM encoder for inst2vec."""

    def __init__(self):
        # TODO(github.com/facebookresearch/CompilerGym/issues/122): Lazily
        # instantiate inst2vec encoder.
        current_directory = os.path.dirname(os.path.abspath(__file__))
        with open(str(f"{current_directory}/dictionary.pickle"), "rb") as f:
            self.vocab = pickle.load(f)
            # print(self.vocab)

        with open(str(f"{current_directory}/embeddings.pickle"), "rb") as f:
            self.embeddings = pickle.load(f)

        self.unknown_vocab_element = self.vocab["!UNK"]

    def preprocess(self, ir: str) -> List[str]:
        """Produce a list of pre-processed statements from an IR."""
        lines = [[x] for x in ir.split("\n")]
        try:
            structs = inst2vec_preprocess.GetStructTypes(ir)
            for line in lines:
                for struct, definition in structs.items():
                    line[0] = line[0].replace(struct, definition)
        except ValueError:
            pass

        preprocessed_lines, _ = inst2vec_preprocess.preprocess(lines)
        preprocessed_texts = [
            inst2vec_preprocess.PreprocessStatement(x[0]) if len(x) else ""
            for x in preprocessed_lines
        ]
        return [x for x in preprocessed_texts if x]

    def encode(self, preprocessed: List[str]) -> List[int]:
        """Produce embedding indices for a list of pre-processed statements."""
        return [
            self.vocab.get(statement, self.unknown_vocab_element)
            for statement in preprocessed
        ]

    def embed(self, encoded: List[int]) -> np.ndarray:
        """Produce a matrix of embeddings from a list of encoded statements."""
        return np.vstack([self.embeddings[index] for index in encoded])
