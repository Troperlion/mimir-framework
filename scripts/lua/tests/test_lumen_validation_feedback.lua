ROOTWORK=ROOTWORK or "."
local F=dofile(ROOTWORK.."/scripts/lua/modules/lumen_validation_feedback.lua")
local options={enabled=true,min_steps=0,alpha=1,threshold=.001,reward=1.05,
  penalty=.7,minimum=.1,maximum=1.5,patience=2,max_penalties=0}
local s={best=math.huge,scale=1,bad=0,penalties=0}
s=F.update(s,1,1,options)
assert(s.feedback=="BASELINE" and s.save_best and s.scale==1)
s=F.update(s,.8,2,options)
assert(s.feedback=="REWARD" and s.scale==1.05 and s.signal>0 and s.save_best)
local duplicate=F.update(s,.1,2,options)
assert(duplicate.scale==s.scale and duplicate.ema==s.ema and not duplicate.save_best)
s=F.update(s,.8,3,options)
assert(s.feedback=="WATCH" and s.bad==1)
s=F.update(s,.8,4,options)
assert(s.feedback=="PENALTY" and math.abs(s.scale-.735)<1e-12 and s.penalties==1)
s=F.update(s,1.2,5,options)
assert(s.feedback=="WATCH" and s.signal<0)
s=F.update(s,0/0,6,options)
assert(s.feedback=="PENALTY" and s.signal==-1 and not s.save_best)
-- Persisted controller state must produce the same next decision on resume.
local resumed={};for k,v in pairs(s) do resumed[k]=v end
local a,b=F.update(s,.7,7,options),F.update(resumed,.7,7,options)
assert(a.feedback==b.feedback and a.scale==b.scale and a.ema==b.ema)
options.enabled=false
b=F.update(a,.1,8,options)
assert(b.scale==a.scale and b.best==a.best and not b.save_best)
options.enabled=true;options.max_penalties=1;options.patience=1
b=F.update({best=.5,scale=.1,bad=0,penalties=0},.8,9,options)
assert(b.scale==.1 and b.stop and b.feedback=="EARLY_STOP")
b=F.update({best=.5,scale=1.5,bad=0,penalties=0},.1,10,options)
assert(b.scale==1.5 and b.feedback=="REWARD")
options.min_steps=20
b=F.update({best=.5,scale=1,bad=0,penalties=0},.1,10,options)
assert(b.feedback=="NEUTRAL" and b.scale==1)
print("LUMEN_VALIDATION_FEEDBACK_OK reward, plateau, regression, invalid, bounds, resume, stop")
