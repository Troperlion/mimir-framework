-- Run with DISPLAY and WAYLAND_DISPLAY unset, or a backend NONE build.
-- Args.parse starts the monitor once; explicit Viz.create requests must then
-- report the unavailable UI repeatedly, without replacing a joinable thread.
local Args=dofile(ROOTWORK.."/scripts/lua/modules/args.lua")
Args.parse({"--viz","--no-csv"})
for attempt=1,5 do
  local ok,err=Mimir.Viz.create({visualization={enabled=true}})
  assert(not ok and type(err)=="string" and #err>0,tostring(err))
end
assert(Mimir.Htop.enable(false))
local ok,err=Mimir.Viz.create({visualization={enabled=true}})
assert(not ok and type(err)=="string" and #err>0,tostring(err))
assert(Mimir.Htop.enable(false))
print("VIZ_START_FAILURE_OK backend="..tostring(Mimir.Viz.backend()))
