local path = os.tmpname()
local value = {
  maximum = math.maxinteger, minimum = math.mininteger,
  text = "é漢字\0tail", ["key\0suffix"] = "value\0suffix",
  array = {math.maxinteger, math.mininteger, 1.25, "x\0y"},
}
assert(write_json(path, value))
local restored = assert(read_json(path))
assert(restored.maximum == math.maxinteger and math.type(restored.maximum) == "integer")
assert(restored.minimum == math.mininteger and math.type(restored.minimum) == "integer")
assert(restored.text == value.text and restored["key\0suffix"] == value["key\0suffix"])
for i, item in ipairs(value.array) do assert(restored.array[i] == item) end
os.remove(path)
print("BRIDGE_JSON_EXACT_INTEGERS_AND_NUL_OK")
