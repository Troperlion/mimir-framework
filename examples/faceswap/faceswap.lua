-- Transfert de visage avec reconstruction VAEConv native Mímir.
local root = ROOTWORK or "."
local Help = dofile(root.."/scripts/lua/modules/help_cli.lua")
Help.auto_exit_help({description="Transfert de visage par VAEConv natif Mímir, puis fusion elliptique.",
  options={"--checkpoint PATH : checkpoint VAEConv RGB 2D entraîné sur des visages",
    "--source PATH, --target PATH : images PPM P6 RGB 8 bits",
    "--source-box X,Y,W,H, --target-box X,Y,W,H : rectangles, origine 0",
    "--output PATH : image PPM résultat (chemin distinct des entrées)",
    "--format FORMAT, --config PATH : options du checkpoint"},
  examples={"./run_mimir.sh --lua examples/faceswap/faceswap.lua -- --checkpoint checkpoint/visages/final --source source.ppm --target cible.ppm --source-box 20,10,100,120 --target-box 80,40,100,120 --output resultat.ppm"}})
local Args = dofile(root.."/scripts/lua/modules/args.lua")
local opts = Args.parse(arg) or {}
local function required(key)
  assert(type(opts[key]) == "string" and opts[key] ~= "", "--"..key.." requis")
  return opts[key]
end
local source_path, target_path, output = required("source"), required("target"), required("output")
assert(output ~= source_path and output ~= target_path, "la sortie doit différer des entrées")
local function read_ppm(path)
  local f = assert(io.open(path, "rb"))
  local data = f:read("*a"); f:close()
  local pos = 1
  local function token()
    while true do
      local _, last = data:find("^%s+", pos)
      if last then pos = last + 1 end
      if data:sub(pos,pos) ~= "#" then break end
      pos = assert(data:find("\n", pos), "commentaire PPM tronqué") + 1
    end
    local value = data:match("^[^%s#]+", pos)
    assert(value, "en-tête PPM tronqué"); pos = pos + #value
    return value
  end
  assert(token() == "P6", "PPM P6 requis")
  local w,h,max = tonumber(token()),tonumber(token()),tonumber(token())
  assert(w and h and w > 0 and h > 0 and w%1 == 0 and h%1 == 0 and max == 255, "PPM RGB 8 bits invalide")
  assert(data:sub(pos,pos):match("%s"), "séparateur PPM absent")
  if data:sub(pos,pos+1) == "\r\n" then pos = pos+2 else pos = pos+1 end
  assert(#data-pos+1 == w*h*3, "taille des pixels PPM invalide")
  local pixels = {}
  for i=1,w*h*3 do pixels[i] = data:byte(pos+i-1) end
  return {w=w,h=h,p=pixels}
end
local function box(key, image)
  local x,y,w,h = required(key):match("^(%d+),(%d+),(%d+),(%d+)$")
  x,y,w,h = tonumber(x),tonumber(y),tonumber(w),tonumber(h)
  assert(x and w>1 and h>1 and x+w<=image.w and y+h<=image.h, "--"..key.." invalide ou hors image")
  return {x=x,y=y,w=w,h=h}
end
local source, target = read_ppm(source_path), read_ppm(target_path)
local sb,tb = box("source-box",source),box("target-box",target)
local Inference = dofile(root.."/scripts/lua/modules/vae_conv_inference.lua")
required("checkpoint")
local ctx = Inference.resolve(opts)
local cfg = ctx.cfg
assert(cfg.image_c == 3 and cfg.conv_mode == "2d" and not cfg.text_cond,
  "checkpoint VAEConv RGB 2D sans conditionnement texte requis")
-- Même ordre RGB entrelacé et normalisation que infer_vae_conv_generate.lua.
local input = {}
for y=0,cfg.image_h-1 do
  for x=0,cfg.image_w-1 do
    local sx = sb.x + math.min(sb.w-1, math.floor((x+0.5)*sb.w/cfg.image_w))
    local sy = sb.y + math.min(sb.h-1, math.floor((y+0.5)*sb.h/cfg.image_h))
    for c=1,3 do input[#input+1] = source.p[(sy*source.w+sx)*3+c]/127.5-1 end
  end
end
local function forward(values, expected)
  local result,err = Mimir.Model.forward(values,false)
  assert(type(result)=="table" and #result==expected, "sortie native invalide: "..tostring(err))
  for _,v in ipairs(result) do assert(v==v and math.abs(v)<math.huge,"sortie native non finie") end
  return result
end
Inference.create_and_load(ctx,"vae_conv","vae_conv/mu")
local latent = forward(input,cfg.latent_dim)
Inference.create_and_load(ctx,"vae_conv_decode","x")
local face = forward(Inference.decoder_input(ctx,latent),cfg.image_w*cfg.image_h*3)
if opts["face-output"] then
  local path = required("face-output")
  assert(path ~= source_path and path ~= target_path and path ~= output, "export visage distinct requis")
  local face_file = assert(io.open(path,"wb"))
  assert(face_file:write(string.format("P6\n%d %d\n255\n",cfg.image_w,cfg.image_h)))
  local bytes = {}
  for i,v in ipairs(face) do bytes[i] = string.char(math.floor(math.max(0,math.min(255,(v+1)*127.5))+0.5)) end
  assert(face_file:write(table.concat(bytes)))
  assert(face_file:close())
end
for y=0,tb.h-1 do
  for x=0,tb.w-1 do
    local nx,ny = 2*(x+0.5)/tb.w-1,2*(y+0.5)/tb.h-1
    local radius = math.sqrt(nx*nx+ny*ny)
    local alpha = math.max(0,math.min(1,(1-radius)/0.2))
    local fx = math.min(cfg.image_w-1,math.floor((x+0.5)*cfg.image_w/tb.w))
    local fy = math.min(cfg.image_h-1,math.floor((y+0.5)*cfg.image_h/tb.h))
    for c=1,3 do
      local i = ((tb.y+y)*target.w+tb.x+x)*3+c
      local value = math.max(0,math.min(255,(face[(fy*cfg.image_w+fx)*3+c]+1)*127.5))
      target.p[i] = math.floor(target.p[i]*(1-alpha)+value*alpha+0.5)
    end
  end
end
local f = assert(io.open(output,"wb"))
assert(f:write(string.format("P6\n%d %d\n255\n",target.w,target.h)))
for y=0,target.h-1 do
  local row = {}
  for i=y*target.w*3+1,(y+1)*target.w*3 do row[#row+1]=string.char(target.p[i]) end
  assert(f:write(table.concat(row)))
end
assert(f:close())
print("FACESWAP_OK "..output)
