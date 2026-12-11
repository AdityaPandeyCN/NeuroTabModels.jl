module NeuroTabModelsEnzymeExt

using Enzyme
using Lux: AutoEnzyme
using NeuroTabModels

import NeuroTabModels.Fit: get_ad_backend
import NeuroTabModels.Models.ModernNCA: _nograd

get_ad_backend(::Val{:enzyme}) = AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))

# Enzyme's `ignore_derivatives`; Reactant lowers the same call to `enzyme.ignore_derivatives`.
_nograd(x::AbstractArray) = Enzyme.ignore_derivatives(x)

end
