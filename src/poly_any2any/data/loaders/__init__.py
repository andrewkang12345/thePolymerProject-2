"""Dataset loader adapters."""

from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.loaders.bigsmiles_conversion import BigSMILESConversionLoader
from poly_any2any.data.loaders.htp_md import HTPMDLoader
from poly_any2any.data.loaders.khazana import KhazanaLoader
from poly_any2any.data.loaders.manual_adapters import (
    OpenAlexAdapter,
    PoLyInfoAdapter,
    PolymerGasSeparationMembraneDBAdapter,
    PolyVERSEAdapter,
    PubChemAdapter,
    USPTOBulkAdapter,
    USPTOLLMAdapter,
)
from poly_any2any.data.loaders.omg import OMGLoader
from poly_any2any.data.loaders.openpoly import OpenPolyLoader
from poly_any2any.data.loaders.polymetrix import PolyMetriXLoader
from poly_any2any.data.loaders.pi1m import PI1MLoader
from poly_any2any.data.loaders.polyone import PolyOne100MLoader, PolyOne1MLoader, PolyOneLoader
from poly_any2any.data.loaders.radonpy import RadonPyLoader
from poly_any2any.data.loaders.toy_fixture import ToyFixtureLoader
from poly_any2any.data.loaders.toporg import ToPoRgLoader

__all__ = [
    "BigSMILESConversionLoader",
    "FixtureBackedDatasetLoader",
    "HTPMDLoader",
    "KhazanaLoader",
    "OMGLoader",
    "OpenPolyLoader",
    "OpenAlexAdapter",
    "PI1MLoader",
    "PoLyInfoAdapter",
    "PolyOneLoader",
    "PolyOne100MLoader",
    "PolyOne1MLoader",
    "PolyVERSEAdapter",
    "PolymerGasSeparationMembraneDBAdapter",
    "PolyMetriXLoader",
    "PubChemAdapter",
    "RadonPyLoader",
    "ToyFixtureLoader",
    "ToPoRgLoader",
    "USPTOBulkAdapter",
    "USPTOLLMAdapter",
]

LOADER_REGISTRY = {
    "toy_fixture": ToyFixtureLoader,
    "omg": OMGLoader,
    "khazana": KhazanaLoader,
    "openpoly": OpenPolyLoader,
    "polymetrix": PolyMetriXLoader,
    "htp_md": HTPMDLoader,
    "pi1m": PI1MLoader,
    "bigsmiles_conversion": BigSMILESConversionLoader,
    "toporg": ToPoRgLoader,
    "polyinfo": PoLyInfoAdapter,
    "polyverse": PolyVERSEAdapter,
    "polyone": PolyOneLoader,
    "polyone_100m": PolyOne100MLoader,
    "polyone_1m": PolyOne1MLoader,
    "radonpy": RadonPyLoader,
    "polymer_gas_separation_membrane_db": PolymerGasSeparationMembraneDBAdapter,
    "pubchem": PubChemAdapter,
    "uspto_bulk": USPTOBulkAdapter,
    "uspto_llm": USPTOLLMAdapter,
    "openalex": OpenAlexAdapter,
}
