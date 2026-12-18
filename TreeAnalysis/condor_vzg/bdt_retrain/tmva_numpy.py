"""Numpy evaluator for a TMVA BDTG (BoostType=Grad) XML weight file.

TMVA: node goes right if x >= cut (cType=1); leaf response = res;
BDTG classification output = 2/(1+exp(-2*sum_trees res)) - 1.
"""
import xml.etree.ElementTree as ET
import numpy as np


class TMVABDTG:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.vars = [v.get("Expression") for v in root.find("Variables")]
        bt = root.find("Options")
        self.opts = {o.get("name"): o.text for o in bt}
        self.trees = []
        for t in root.find("Weights"):
            ivar, cut, ctype, res, left, right = [], [], [], [], [], []

            def add(node):
                k = len(ivar)
                ivar.append(int(node.get("IVar"))); cut.append(float(node.get("Cut")))
                ctype.append(int(node.get("cType"))); res.append(float(node.get("res")))
                left.append(-1); right.append(-1)
                for ch in node.findall("Node"):
                    j = add(ch)
                    if ch.get("pos") == "l": left[k] = j
                    else: right[k] = j
                return k
            add(t.find("Node"))
            self.trees.append(tuple(np.array(a) for a in (ivar, cut, ctype, res, left, right)))

    def raw(self, X):
        X = np.asarray(X, dtype=np.float64)
        tot = np.zeros(len(X))
        rows = np.arange(len(X))
        for ivar, cut, ctype, res, left, right in self.trees:
            node = np.zeros(len(X), dtype=np.int64)
            while True:
                leaf = left[node] < 0
                if leaf.all(): break
                nl = ~leaf
                iv = ivar[node[nl]]
                x = X[rows[nl], iv]
                goright = x >= cut[node[nl]]
                goright = np.where(ctype[node[nl]] == 1, goright, ~goright)
                node[nl] = np.where(goright, right[node[nl]], left[node[nl]])
            tot += res[node]
        return tot

    def __call__(self, X):
        return 2.0 / (1.0 + np.exp(-2.0 * self.raw(X))) - 1.0
