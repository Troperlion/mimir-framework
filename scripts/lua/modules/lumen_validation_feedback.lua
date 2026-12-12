-- Validation feedback changes subsequent training steps only.
local M = {}
local function finite(x) return type(x)=="number" and x==x and math.abs(x)<math.huge end
function M.update(state, score, step, options)
  local s={}
  for k,v in pairs(state) do s[k]=v end
  s.feedback="NEUTRAL";s.signal=0;s.save_best=false;s.stop=false
  if s.last_step==step then return s end
  if not finite(score) or not finite(s.ema) then s.ema=score
  else s.ema=options.alpha*score+(1-options.alpha)*s.ema end
  if not options.enabled or step<options.min_steps then return s end
  s.last_step=step
  if not finite(s.ema) then
    s.bad=options.patience;s.signal=-1
  elseif not finite(s.best) then
    s.best=s.ema;s.bad=0;s.feedback="BASELINE";s.save_best=true
  else
    s.signal=(s.best-s.ema)/math.max(math.abs(s.best),1e-12)
    if s.signal>options.threshold then
      s.scale=math.min(options.maximum,s.scale*options.reward)
      s.best=s.ema;s.bad=0;s.feedback="REWARD";s.save_best=true
    else
      -- A plateau must eventually trigger adaptation, just like regression.
      s.bad=s.bad+1;s.feedback="WATCH"
    end
  end
  if s.bad>=options.patience then
    s.scale=math.max(options.minimum,s.scale*options.penalty)
    s.bad=0;s.penalties=s.penalties+1;s.feedback="PENALTY"
    if options.max_penalties>0 and s.penalties>=options.max_penalties then
      s.stop=true;s.feedback="EARLY_STOP"
    end
  end
  return s
end
return M
