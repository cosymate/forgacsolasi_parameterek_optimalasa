"""Modellalkotás diszkrét pontokból (D-terv D.5): log-lineáris, Colding, Gauss-folyamat, RBF + LOO-modellválasztás."""
from .gp import GPModell
from .loglinearis import PontLoglin, illeszt as loglin_illeszt
from .rbf import RBFModell
from .valasztas import Jelolt, ModellEredmeny, NEV, modellt_epit
