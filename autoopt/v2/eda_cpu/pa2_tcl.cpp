#include <tcl.h>

#include <exception>
#include <string>

#include "ord/OpenRoad.hh"
#include "triton_route/TritonRoute.h"

namespace {
int runWorker(ClientData, Tcl_Interp* interp, int objc, Tcl_Obj* const objv[])
{
  if (objc != 4) {
    Tcl_WrongNumArgs(interp, 1, objv, "dump_directory worker_name drc_report");
    return TCL_ERROR;
  }
  const std::string root = Tcl_GetString(objv[1]);
  const std::string worker = root + "/" + Tcl_GetString(objv[2]);
  const std::string report = Tcl_GetString(objv[3]);
  try {
    auto* router = ord::OpenRoad::openRoad()->getTritonRoute();
    // The same documented inputs and initialization order as upstream's
    // detailed_route_run_worker. The local debugSingleWorker definition
    // calls the extension's reloadedMain/route_queue and patched routeNet.
    router->updateGlobals((root + "/init_globals.bin").c_str());
    router->resetDb((root + "/design.odb").c_str());
    router->updateGlobals((worker + "/globals.bin").c_str());
    router->updateDesign((worker + "/updates.bin").c_str());
    router->updateGlobals((worker + "/worker_globals.bin").c_str());
    router->debugSingleWorker(worker, report);
    return TCL_OK;
  } catch (const std::exception& e) {
    Tcl_SetObjResult(interp, Tcl_NewStringObj(e.what(), -1));
    return TCL_ERROR;
  }
}
// Mirrors the three arguments used by the pinned course's 06_detail_route.tcl.
// The same setParams/main pathway runs the complete detailed-router stage.
#ifdef PA2_PLUGIN_STAGE
int runStage(ClientData, Tcl_Interp* interp, int objc, Tcl_Obj* const objv[])
{
  if (objc < 3 || (objc % 2) == 0) {
    Tcl_WrongNumArgs(
        interp, 1, objv, "-output_drc path ?-verbose n? ?-droute_end_iter n?");
    return TCL_ERROR;
  }
  drt::ParamStruct p{};
  p.enableViaGen = true;
  p.doPa = true;
  p.orSeed = -1;
  for (int i = 1; i < objc; i += 2) {
    std::string key = Tcl_GetString(objv[i]);
    if (key == "-output_drc")
      p.outputDrcFile = Tcl_GetString(objv[i + 1]);
    else if (key == "-verbose" || key == "-droute_end_iter") {
      int v;
      if (Tcl_GetIntFromObj(interp, objv[i + 1], &v) != TCL_OK)
        return TCL_ERROR;
      if (key == "-verbose")
        p.verbose = v;
      else
        p.drouteEndIter = v;
    } else {
      Tcl_SetObjResult(interp,
                       Tcl_NewStringObj("unsupported course stage option", -1));
      return TCL_ERROR;
    }
  }
  try {
    auto* router = ord::OpenRoad::openRoad()->getTritonRoute();
    router->setParams(p);
    router->main();
    router->setDistributed(false);
    return TCL_OK;
  } catch (const std::exception& e) {
    Tcl_SetObjResult(interp, Tcl_NewStringObj(e.what(), -1));
    return TCL_ERROR;
  }
}
#endif
}  // namespace

extern "C" int Pa2drt_Init(Tcl_Interp* interp)
{
  if (Tcl_Eval(interp, "namespace eval ::pa2drt {}") != TCL_OK)
    return TCL_ERROR;
  Tcl_CreateObjCommand(
      interp, "::pa2drt::run_worker", runWorker, nullptr, nullptr);
#ifdef PA2_PLUGIN_STAGE
  Tcl_CreateObjCommand(
      interp, "::pa2drt::detailed_route", runStage, nullptr, nullptr);
#endif
  return Tcl_PkgProvide(interp, "pa2drt", "1.0");
}
