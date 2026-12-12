-- Executes through Mimir's real registered Lua API, in the native payload.
io.stdout:setvbuf('no')
print('Mimir bare metal - console Lua native')
print(':help, :smoke, :exit ; Lua et API Mimir disponibles. =expression affiche une valeur.')
while true do
    io.write('mimir> ')
    local line = io.read('*l')
    if not line or line == ':exit' then break end
    if line == ':help' then
        print('Exemple : =Mimir ~= nil ; dofile("/firmware/smoke.lua") entraine le modele natif.')
    elseif line == ':smoke' then
        local ok, err = pcall(dofile, '/firmware/smoke.lua')
        if not ok then print(tostring(err)) end
    elseif line ~= '' then
        local code = line:sub(1,1) == '=' and ('return ' .. line:sub(2)) or line
        local chunk, err = load(code, '=console', 't', _G)
        if not chunk then print(tostring(err)) else
            local values = table.pack(pcall(chunk))
            if not values[1] then print(tostring(values[2])) else
                for i = 2, values.n do io.write(tostring(values[i]), i == values.n and '\n' or '\t') end
            end
        end
    end
end
print('MIMIR_CONSOLE_EXIT')
