// Generated from the native Lua registry. Do not edit.
// Each argument list preserves Lua positional/optional arguments; use Value::Null to skip one.
#[allow(non_snake_case)] pub mod Allocator {
    /// Native Mimir.Allocator.configure(cfg).
    pub fn r#configure(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Allocator.configure", args) }
    pub mod r#configure { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Allocator.configure", args) } }
    /// Native Mimir.Allocator.getStats().
    pub fn r#getStats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Allocator.getStats", args) }
    pub mod r#getStats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Allocator.getStats", args) } }
    /// Native Mimir.Allocator.get_stats().
    pub fn r#get_stats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Allocator.get_stats", args) }
    pub mod r#get_stats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Allocator.get_stats", args) } }
    /// Native Mimir.Allocator.printStats().
    pub fn r#printStats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Allocator.printStats", args) }
    pub mod r#printStats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Allocator.printStats", args) } }
    /// Native Mimir.Allocator.print_stats().
    pub fn r#print_stats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Allocator.print_stats", args) }
    pub mod r#print_stats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Allocator.print_stats", args) } }
}
#[allow(non_snake_case)] pub mod Architectures {
    /// Native Mimir.Architectures.available().
    pub fn r#available(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Architectures.available", args) }
    pub mod r#available { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Architectures.available", args) } }
    /// Native Mimir.Architectures.default_config(name).
    pub fn r#default_config(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Architectures.default_config", args) }
    pub mod r#default_config { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Architectures.default_config", args) } }
    /// Native Mimir.Architectures.dtypes().
    pub fn r#dtypes(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Architectures.dtypes", args) }
    pub mod r#dtypes { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Architectures.dtypes", args) } }
    /// Native Mimir.Architectures.info(name).
    pub fn r#info(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Architectures.info", args) }
    pub mod r#info { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Architectures.info", args) } }
}
#[allow(non_snake_case)] pub mod Benchmark {
    /// Native Mimir.Benchmark.now().
    pub fn r#now(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Benchmark.now", args) }
    pub mod r#now { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Benchmark.now", args) } }
}
#[allow(non_snake_case)] pub mod Checkpoint {
    /// Native Mimir.Checkpoint.load(path, format, options).
    pub fn r#load(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Checkpoint.load", args) }
    pub mod r#load { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Checkpoint.load", args) } }
    /// Native Mimir.Checkpoint.save(path, format, options).
    pub fn r#save(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Checkpoint.save", args) }
    pub mod r#save { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Checkpoint.save", args) } }
}
#[allow(non_snake_case)] pub mod Database {
    /// Native Mimir.Database.load(dir, target_w, target_h, min_modalities).
    pub fn r#load(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Database.load", args) }
    pub mod r#load { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Database.load", args) } }
}
#[allow(non_snake_case)] pub mod Dataset {
    /// Native Mimir.Dataset.get(index, load_image).
    pub fn r#get(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Dataset.get", args) }
    pub mod r#get { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Dataset.get", args) } }
    /// Native Mimir.Dataset.load(dir, target_w, target_h, min_modalities, use_cache, cache_path, max_ram_mb, lazy_loading, profile, split).
    pub fn r#load(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Dataset.load", args) }
    pub mod r#load { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Dataset.load", args) } }
    /// Native Mimir.Dataset.prefetch(indices, load_image).
    pub fn r#prefetch(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Dataset.prefetch", args) }
    pub mod r#prefetch { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Dataset.prefetch", args) } }
    /// Native Mimir.Dataset.prefetch_stats().
    pub fn r#prefetch_stats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Dataset.prefetch_stats", args) }
    pub mod r#prefetch_stats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Dataset.prefetch_stats", args) } }
    /// Native Mimir.Dataset.prepare_sequences(max_length).
    pub fn r#prepare_sequences(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Dataset.prepare_sequences", args) }
    pub mod r#prepare_sequences { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Dataset.prepare_sequences", args) } }
    /// Native Mimir.Dataset.release(index).
    pub fn r#release(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Dataset.release", args) }
    pub mod r#release { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Dataset.release", args) } }
}
#[allow(non_snake_case)] pub mod Distributed {
    /// Native Mimir.Distributed.barrier().
    pub fn r#barrier(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Distributed.barrier", args) }
    pub mod r#barrier { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Distributed.barrier", args) } }
    /// Native Mimir.Distributed.initialize().
    pub fn r#initialize(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Distributed.initialize", args) }
    pub mod r#initialize { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Distributed.initialize", args) } }
    /// Native Mimir.Distributed.is_main_process().
    pub fn r#is_main_process(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Distributed.is_main_process", args) }
    pub mod r#is_main_process { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Distributed.is_main_process", args) } }
    /// Native Mimir.Distributed.rank().
    pub fn r#rank(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Distributed.rank", args) }
    pub mod r#rank { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Distributed.rank", args) } }
    /// Native Mimir.Distributed.shutdown().
    pub fn r#shutdown(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Distributed.shutdown", args) }
    pub mod r#shutdown { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Distributed.shutdown", args) } }
    /// Native Mimir.Distributed.world_size().
    pub fn r#world_size(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Distributed.world_size", args) }
    pub mod r#world_size { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Distributed.world_size", args) } }
}
#[allow(non_snake_case)] pub mod FPGA {
    /// Native Mimir.FPGA.read_gpio(connector, site).
    pub fn r#read_gpio(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("FPGA.read_gpio", args) }
    pub mod r#read_gpio { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("FPGA.read_gpio", args) } }
    /// Native Mimir.FPGA.setRgbLed(color, lease_seconds).
    pub fn r#setRgbLed(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("FPGA.setRgbLed", args) }
    pub mod r#setRgbLed { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("FPGA.setRgbLed", args) } }
    /// Native Mimir.FPGA.set_gpio_input(connector, site).
    pub fn r#set_gpio_input(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("FPGA.set_gpio_input", args) }
    pub mod r#set_gpio_input { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("FPGA.set_gpio_input", args) } }
    /// Native Mimir.FPGA.set_rgb_led(color, lease_seconds).
    pub fn r#set_rgb_led(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("FPGA.set_rgb_led", args) }
    pub mod r#set_rgb_led { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("FPGA.set_rgb_led", args) } }
    /// Native Mimir.FPGA.write_gpio(connector, site, level, lease_seconds).
    pub fn r#write_gpio(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("FPGA.write_gpio", args) }
    pub mod r#write_gpio { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("FPGA.write_gpio", args) } }
}
#[allow(non_snake_case)] pub mod Guard {
    /// Native Mimir.Guard.getStats().
    pub fn r#getStats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Guard.getStats", args) }
    pub mod r#getStats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Guard.getStats", args) } }
    /// Native Mimir.Guard.get_stats().
    pub fn r#get_stats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Guard.get_stats", args) }
    pub mod r#get_stats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Guard.get_stats", args) } }
    /// Native Mimir.Guard.printStats().
    pub fn r#printStats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Guard.printStats", args) }
    pub mod r#printStats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Guard.printStats", args) } }
    /// Native Mimir.Guard.print_stats().
    pub fn r#print_stats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Guard.print_stats", args) }
    pub mod r#print_stats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Guard.print_stats", args) } }
    /// Native Mimir.Guard.reset().
    pub fn r#reset(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Guard.reset", args) }
    pub mod r#reset { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Guard.reset", args) } }
    /// Native Mimir.Guard.setLimit(limit_mb).
    pub fn r#setLimit(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Guard.setLimit", args) }
    pub mod r#setLimit { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Guard.setLimit", args) } }
    /// Native Mimir.Guard.set_limit(limit_mb).
    pub fn r#set_limit(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Guard.set_limit", args) }
    pub mod r#set_limit { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Guard.set_limit", args) } }
}
#[allow(non_snake_case)] pub mod Htop {
    /// Native Mimir.Htop.clear().
    pub fn r#clear(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Htop.clear", args) }
    pub mod r#clear { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Htop.clear", args) } }
    /// Native Mimir.Htop.create(config).
    pub fn r#create(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Htop.create", args) }
    pub mod r#create { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Htop.create", args) } }
    /// Native Mimir.Htop.enable(enabled).
    pub fn r#enable(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Htop.enable", args) }
    pub mod r#enable { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Htop.enable", args) } }
    /// Native Mimir.Htop.render().
    pub fn r#render(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Htop.render", args) }
    pub mod r#render { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Htop.render", args) } }
    /// Native Mimir.Htop.update(metrics, ...).
    pub fn r#update(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Htop.update", args) }
    pub mod r#update { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Htop.update", args) } }
}
#[allow(non_snake_case)] pub mod IO {
    /// Native Mimir.IO.readImageRGBU8(path, target_w, target_h).
    pub fn r#readImageRGBU8(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("IO.readImageRGBU8", args) }
    pub mod r#readImageRGBU8 { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("IO.readImageRGBU8", args) } }
    /// Native Mimir.IO.read_image_rgb_u8(path, target_w, target_h).
    pub fn r#read_image_rgb_u8(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("IO.read_image_rgb_u8", args) }
    pub mod r#read_image_rgb_u8 { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("IO.read_image_rgb_u8", args) } }
    /// Native Mimir.IO.suppressStdoutLogs(enabled).
    pub fn r#suppressStdoutLogs(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("IO.suppressStdoutLogs", args) }
    pub mod r#suppressStdoutLogs { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("IO.suppressStdoutLogs", args) } }
    /// Native Mimir.IO.suppress_stdout_logs(enabled).
    pub fn r#suppress_stdout_logs(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("IO.suppress_stdout_logs", args) }
    pub mod r#suppress_stdout_logs { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("IO.suppress_stdout_logs", args) } }
}
#[allow(non_snake_case)] pub mod Layers {
    /// Native Mimir.Layers.Abs().
    pub fn r#Abs(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Abs", args) }
    pub mod r#Abs { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Abs", args) } }
    /// Native Mimir.Layers.AdaptiveAvgPool2d().
    pub fn r#AdaptiveAvgPool2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.AdaptiveAvgPool2d", args) }
    pub mod r#AdaptiveAvgPool2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.AdaptiveAvgPool2d", args) } }
    /// Native Mimir.Layers.Add().
    pub fn r#Add(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Add", args) }
    pub mod r#Add { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Add", args) } }
    /// Native Mimir.Layers.AlphaDropout().
    pub fn r#AlphaDropout(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.AlphaDropout", args) }
    pub mod r#AlphaDropout { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.AlphaDropout", args) } }
    /// Native Mimir.Layers.AvgPool1d().
    pub fn r#AvgPool1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.AvgPool1d", args) }
    pub mod r#AvgPool1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.AvgPool1d", args) } }
    /// Native Mimir.Layers.AvgPool2d().
    pub fn r#AvgPool2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.AvgPool2d", args) }
    pub mod r#AvgPool2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.AvgPool2d", args) } }
    /// Native Mimir.Layers.BatchMatMul().
    pub fn r#BatchMatMul(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.BatchMatMul", args) }
    pub mod r#BatchMatMul { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.BatchMatMul", args) } }
    /// Native Mimir.Layers.BatchNorm1d().
    pub fn r#BatchNorm1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.BatchNorm1d", args) }
    pub mod r#BatchNorm1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.BatchNorm1d", args) } }
    /// Native Mimir.Layers.BatchNorm2d().
    pub fn r#BatchNorm2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.BatchNorm2d", args) }
    pub mod r#BatchNorm2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.BatchNorm2d", args) } }
    /// Native Mimir.Layers.Bilinear().
    pub fn r#Bilinear(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Bilinear", args) }
    pub mod r#Bilinear { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Bilinear", args) } }
    /// Native Mimir.Layers.CausalDepthwiseConv1d().
    pub fn r#CausalDepthwiseConv1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.CausalDepthwiseConv1d", args) }
    pub mod r#CausalDepthwiseConv1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.CausalDepthwiseConv1d", args) } }
    /// Native Mimir.Layers.Chunk().
    pub fn r#Chunk(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Chunk", args) }
    pub mod r#Chunk { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Chunk", args) } }
    /// Native Mimir.Layers.Concat().
    pub fn r#Concat(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Concat", args) }
    pub mod r#Concat { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Concat", args) } }
    /// Native Mimir.Layers.Constant().
    pub fn r#Constant(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Constant", args) }
    pub mod r#Constant { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Constant", args) } }
    /// Native Mimir.Layers.Conv1d().
    pub fn r#Conv1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Conv1d", args) }
    pub mod r#Conv1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Conv1d", args) } }
    /// Native Mimir.Layers.Conv2d().
    pub fn r#Conv2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Conv2d", args) }
    pub mod r#Conv2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Conv2d", args) } }
    /// Native Mimir.Layers.Conv3d(...).
    pub fn r#Conv3d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Conv3d", args) }
    pub mod r#Conv3d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Conv3d", args) } }
    /// Native Mimir.Layers.Conv4d(...).
    pub fn r#Conv4d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Conv4d", args) }
    pub mod r#Conv4d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Conv4d", args) } }
    /// Native Mimir.Layers.ConvTranspose2d().
    pub fn r#ConvTranspose2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ConvTranspose2d", args) }
    pub mod r#ConvTranspose2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ConvTranspose2d", args) } }
    /// Native Mimir.Layers.Cos().
    pub fn r#Cos(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Cos", args) }
    pub mod r#Cos { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Cos", args) } }
    /// Native Mimir.Layers.CrossAttention().
    pub fn r#CrossAttention(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.CrossAttention", args) }
    pub mod r#CrossAttention { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.CrossAttention", args) } }
    /// Native Mimir.Layers.DepthwiseConv2d().
    pub fn r#DepthwiseConv2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.DepthwiseConv2d", args) }
    pub mod r#DepthwiseConv2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.DepthwiseConv2d", args) } }
    /// Native Mimir.Layers.Divide().
    pub fn r#Divide(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Divide", args) }
    pub mod r#Divide { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Divide", args) } }
    /// Native Mimir.Layers.Dropout().
    pub fn r#Dropout(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Dropout", args) }
    pub mod r#Dropout { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Dropout", args) } }
    /// Native Mimir.Layers.Dropout2d().
    pub fn r#Dropout2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Dropout2d", args) }
    pub mod r#Dropout2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Dropout2d", args) } }
    /// Native Mimir.Layers.Embedding().
    pub fn r#Embedding(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Embedding", args) }
    pub mod r#Embedding { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Embedding", args) } }
    /// Native Mimir.Layers.EmbeddingBag().
    pub fn r#EmbeddingBag(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.EmbeddingBag", args) }
    pub mod r#EmbeddingBag { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.EmbeddingBag", args) } }
    /// Native Mimir.Layers.Exp().
    pub fn r#Exp(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Exp", args) }
    pub mod r#Exp { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Exp", args) } }
    /// Native Mimir.Layers.Flatten().
    pub fn r#Flatten(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Flatten", args) }
    pub mod r#Flatten { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Flatten", args) } }
    /// Native Mimir.Layers.GEGLU().
    pub fn r#GEGLU(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.GEGLU", args) }
    pub mod r#GEGLU { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.GEGLU", args) } }
    /// Native Mimir.Layers.GELU().
    pub fn r#GELU(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.GELU", args) }
    pub mod r#GELU { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.GELU", args) } }
    /// Native Mimir.Layers.GRU().
    pub fn r#GRU(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.GRU", args) }
    pub mod r#GRU { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.GRU", args) } }
    /// Native Mimir.Layers.GatedDeltaNet(...).
    pub fn r#GatedDeltaNet(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.GatedDeltaNet", args) }
    pub mod r#GatedDeltaNet { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.GatedDeltaNet", args) } }
    /// Native Mimir.Layers.GatedQueryAttention(...).
    pub fn r#GatedQueryAttention(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.GatedQueryAttention", args) }
    pub mod r#GatedQueryAttention { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.GatedQueryAttention", args) } }
    /// Native Mimir.Layers.GlobalAvgPool2d().
    pub fn r#GlobalAvgPool2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.GlobalAvgPool2d", args) }
    pub mod r#GlobalAvgPool2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.GlobalAvgPool2d", args) } }
    /// Native Mimir.Layers.GroupNorm().
    pub fn r#GroupNorm(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.GroupNorm", args) }
    pub mod r#GroupNorm { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.GroupNorm", args) } }
    /// Native Mimir.Layers.HardSigmoid().
    pub fn r#HardSigmoid(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.HardSigmoid", args) }
    pub mod r#HardSigmoid { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.HardSigmoid", args) } }
    /// Native Mimir.Layers.HardSwish().
    pub fn r#HardSwish(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.HardSwish", args) }
    pub mod r#HardSwish { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.HardSwish", args) } }
    /// Native Mimir.Layers.Identity().
    pub fn r#Identity(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Identity", args) }
    pub mod r#Identity { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Identity", args) } }
    /// Native Mimir.Layers.InstanceNorm2d().
    pub fn r#InstanceNorm2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.InstanceNorm2d", args) }
    pub mod r#InstanceNorm2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.InstanceNorm2d", args) } }
    /// Native Mimir.Layers.LSTM().
    pub fn r#LSTM(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.LSTM", args) }
    pub mod r#LSTM { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.LSTM", args) } }
    /// Native Mimir.Layers.Lambda().
    pub fn r#Lambda(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Lambda", args) }
    pub mod r#Lambda { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Lambda", args) } }
    /// Native Mimir.Layers.LayerNorm().
    pub fn r#LayerNorm(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.LayerNorm", args) }
    pub mod r#LayerNorm { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.LayerNorm", args) } }
    /// Native Mimir.Layers.LeakyReLU().
    pub fn r#LeakyReLU(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.LeakyReLU", args) }
    pub mod r#LeakyReLU { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.LeakyReLU", args) } }
    /// Native Mimir.Layers.Linear().
    pub fn r#Linear(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Linear", args) }
    pub mod r#Linear { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Linear", args) } }
    /// Native Mimir.Layers.LogAbs().
    pub fn r#LogAbs(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.LogAbs", args) }
    pub mod r#LogAbs { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.LogAbs", args) } }
    /// Native Mimir.Layers.LogSoftmax().
    pub fn r#LogSoftmax(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.LogSoftmax", args) }
    pub mod r#LogSoftmax { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.LogSoftmax", args) } }
    /// Native Mimir.Layers.LowerTriangular().
    pub fn r#LowerTriangular(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.LowerTriangular", args) }
    pub mod r#LowerTriangular { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.LowerTriangular", args) } }
    /// Native Mimir.Layers.MatMul().
    pub fn r#MatMul(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.MatMul", args) }
    pub mod r#MatMul { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.MatMul", args) } }
    /// Native Mimir.Layers.MaxPool1d().
    pub fn r#MaxPool1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.MaxPool1d", args) }
    pub mod r#MaxPool1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.MaxPool1d", args) } }
    /// Native Mimir.Layers.MaxPool2d().
    pub fn r#MaxPool2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.MaxPool2d", args) }
    pub mod r#MaxPool2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.MaxPool2d", args) } }
    /// Native Mimir.Layers.Maximum().
    pub fn r#Maximum(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Maximum", args) }
    pub mod r#Maximum { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Maximum", args) } }
    /// Native Mimir.Layers.Minimum().
    pub fn r#Minimum(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Minimum", args) }
    pub mod r#Minimum { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Minimum", args) } }
    /// Native Mimir.Layers.Mish().
    pub fn r#Mish(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Mish", args) }
    pub mod r#Mish { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Mish", args) } }
    /// Native Mimir.Layers.MultiHeadAttention().
    pub fn r#MultiHeadAttention(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.MultiHeadAttention", args) }
    pub mod r#MultiHeadAttention { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.MultiHeadAttention", args) } }
    /// Native Mimir.Layers.Multiply().
    pub fn r#Multiply(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Multiply", args) }
    pub mod r#Multiply { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Multiply", args) } }
    /// Native Mimir.Layers.NMS().
    pub fn r#NMS(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.NMS", args) }
    pub mod r#NMS { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.NMS", args) } }
    /// Native Mimir.Layers.PatchEmbed(...).
    pub fn r#PatchEmbed(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.PatchEmbed", args) }
    pub mod r#PatchEmbed { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.PatchEmbed", args) } }
    /// Native Mimir.Layers.Permute().
    pub fn r#Permute(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Permute", args) }
    pub mod r#Permute { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Permute", args) } }
    /// Native Mimir.Layers.PixelShuffle().
    pub fn r#PixelShuffle(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.PixelShuffle", args) }
    pub mod r#PixelShuffle { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.PixelShuffle", args) } }
    /// Native Mimir.Layers.RMSNorm().
    pub fn r#RMSNorm(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.RMSNorm", args) }
    pub mod r#RMSNorm { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.RMSNorm", args) } }
    /// Native Mimir.Layers.RNN().
    pub fn r#RNN(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.RNN", args) }
    pub mod r#RNN { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.RNN", args) } }
    /// Native Mimir.Layers.ReLU().
    pub fn r#ReLU(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ReLU", args) }
    pub mod r#ReLU { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ReLU", args) } }
    /// Native Mimir.Layers.ReciprocalNoNan().
    pub fn r#ReciprocalNoNan(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ReciprocalNoNan", args) }
    pub mod r#ReciprocalNoNan { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ReciprocalNoNan", args) } }
    /// Native Mimir.Layers.ReduceMax().
    pub fn r#ReduceMax(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ReduceMax", args) }
    pub mod r#ReduceMax { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ReduceMax", args) } }
    /// Native Mimir.Layers.ReduceMean().
    pub fn r#ReduceMean(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ReduceMean", args) }
    pub mod r#ReduceMean { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ReduceMean", args) } }
    /// Native Mimir.Layers.ReduceMin().
    pub fn r#ReduceMin(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ReduceMin", args) }
    pub mod r#ReduceMin { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ReduceMin", args) } }
    /// Native Mimir.Layers.ReduceProd().
    pub fn r#ReduceProd(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ReduceProd", args) }
    pub mod r#ReduceProd { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ReduceProd", args) } }
    /// Native Mimir.Layers.ReduceSum().
    pub fn r#ReduceSum(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ReduceSum", args) }
    pub mod r#ReduceSum { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ReduceSum", args) } }
    /// Native Mimir.Layers.ReflectionPad2d().
    pub fn r#ReflectionPad2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ReflectionPad2d", args) }
    pub mod r#ReflectionPad2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ReflectionPad2d", args) } }
    /// Native Mimir.Layers.Reparameterize(...).
    pub fn r#Reparameterize(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Reparameterize", args) }
    pub mod r#Reparameterize { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Reparameterize", args) } }
    /// Native Mimir.Layers.ReplicationPad2d().
    pub fn r#ReplicationPad2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ReplicationPad2d", args) }
    pub mod r#ReplicationPad2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ReplicationPad2d", args) } }
    /// Native Mimir.Layers.Reshape().
    pub fn r#Reshape(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Reshape", args) }
    pub mod r#Reshape { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Reshape", args) } }
    /// Native Mimir.Layers.SelfAttention().
    pub fn r#SelfAttention(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.SelfAttention", args) }
    pub mod r#SelfAttention { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.SelfAttention", args) } }
    /// Native Mimir.Layers.SiLU().
    pub fn r#SiLU(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.SiLU", args) }
    pub mod r#SiLU { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.SiLU", args) } }
    /// Native Mimir.Layers.Sigmoid().
    pub fn r#Sigmoid(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Sigmoid", args) }
    pub mod r#Sigmoid { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Sigmoid", args) } }
    /// Native Mimir.Layers.Sign().
    pub fn r#Sign(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Sign", args) }
    pub mod r#Sign { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Sign", args) } }
    /// Native Mimir.Layers.Sin().
    pub fn r#Sin(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Sin", args) }
    pub mod r#Sin { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Sin", args) } }
    /// Native Mimir.Layers.Softmax().
    pub fn r#Softmax(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Softmax", args) }
    pub mod r#Softmax { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Softmax", args) } }
    /// Native Mimir.Layers.Softplus().
    pub fn r#Softplus(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Softplus", args) }
    pub mod r#Softplus { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Softplus", args) } }
    /// Native Mimir.Layers.Split().
    pub fn r#Split(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Split", args) }
    pub mod r#Split { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Split", args) } }
    /// Native Mimir.Layers.SqrtAbs().
    pub fn r#SqrtAbs(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.SqrtAbs", args) }
    pub mod r#SqrtAbs { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.SqrtAbs", args) } }
    /// Native Mimir.Layers.Square().
    pub fn r#Square(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Square", args) }
    pub mod r#Square { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Square", args) } }
    /// Native Mimir.Layers.SquaredReLU().
    pub fn r#SquaredReLU(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.SquaredReLU", args) }
    pub mod r#SquaredReLU { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.SquaredReLU", args) } }
    /// Native Mimir.Layers.Squeeze().
    pub fn r#Squeeze(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Squeeze", args) }
    pub mod r#Squeeze { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Squeeze", args) } }
    /// Native Mimir.Layers.Stack().
    pub fn r#Stack(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Stack", args) }
    pub mod r#Stack { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Stack", args) } }
    /// Native Mimir.Layers.Subtract().
    pub fn r#Subtract(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Subtract", args) }
    pub mod r#Subtract { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Subtract", args) } }
    /// Native Mimir.Layers.SwiGLU().
    pub fn r#SwiGLU(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.SwiGLU", args) }
    pub mod r#SwiGLU { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.SwiGLU", args) } }
    /// Native Mimir.Layers.Tanh().
    pub fn r#Tanh(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Tanh", args) }
    pub mod r#Tanh { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Tanh", args) } }
    /// Native Mimir.Layers.TokenMeanPool().
    pub fn r#TokenMeanPool(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.TokenMeanPool", args) }
    pub mod r#TokenMeanPool { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.TokenMeanPool", args) } }
    /// Native Mimir.Layers.Transpose().
    pub fn r#Transpose(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Transpose", args) }
    pub mod r#Transpose { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Transpose", args) } }
    /// Native Mimir.Layers.Unsqueeze().
    pub fn r#Unsqueeze(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.Unsqueeze", args) }
    pub mod r#Unsqueeze { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.Unsqueeze", args) } }
    /// Native Mimir.Layers.UpsampleBicubic().
    pub fn r#UpsampleBicubic(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.UpsampleBicubic", args) }
    pub mod r#UpsampleBicubic { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.UpsampleBicubic", args) } }
    /// Native Mimir.Layers.UpsampleBilinear().
    pub fn r#UpsampleBilinear(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.UpsampleBilinear", args) }
    pub mod r#UpsampleBilinear { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.UpsampleBilinear", args) } }
    /// Native Mimir.Layers.UpsampleNearest().
    pub fn r#UpsampleNearest(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.UpsampleNearest", args) }
    pub mod r#UpsampleNearest { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.UpsampleNearest", args) } }
    /// Native Mimir.Layers.View().
    pub fn r#View(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.View", args) }
    pub mod r#View { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.View", args) } }
    /// Native Mimir.Layers.ZeroPad2d().
    pub fn r#ZeroPad2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.ZeroPad2d", args) }
    pub mod r#ZeroPad2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.ZeroPad2d", args) } }
    /// Native Mimir.Layers.abs(...).
    pub fn r#abs(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.abs", args) }
    pub mod r#abs { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.abs", args) } }
    /// Native Mimir.Layers.activation(...).
    pub fn r#activation(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.activation", args) }
    pub mod r#activation { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.activation", args) } }
    /// Native Mimir.Layers.adaptiveavgpool2d(...).
    pub fn r#adaptiveavgpool2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.adaptiveavgpool2d", args) }
    pub mod r#adaptiveavgpool2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.adaptiveavgpool2d", args) } }
    /// Native Mimir.Layers.add(...).
    pub fn r#add(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.add", args) }
    pub mod r#add { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.add", args) } }
    /// Native Mimir.Layers.alphadropout(...).
    pub fn r#alphadropout(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.alphadropout", args) }
    pub mod r#alphadropout { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.alphadropout", args) } }
    /// Native Mimir.Layers.attention(...).
    pub fn r#attention(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.attention", args) }
    pub mod r#attention { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.attention", args) } }
    /// Native Mimir.Layers.available().
    pub fn r#available(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.available", args) }
    pub mod r#available { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.available", args) } }
    /// Native Mimir.Layers.avgpool1d(...).
    pub fn r#avgpool1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.avgpool1d", args) }
    pub mod r#avgpool1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.avgpool1d", args) } }
    /// Native Mimir.Layers.avgpool2d(...).
    pub fn r#avgpool2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.avgpool2d", args) }
    pub mod r#avgpool2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.avgpool2d", args) } }
    /// Native Mimir.Layers.batchmatmul(...).
    pub fn r#batchmatmul(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.batchmatmul", args) }
    pub mod r#batchmatmul { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.batchmatmul", args) } }
    /// Native Mimir.Layers.batchnorm(...).
    pub fn r#batchnorm(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.batchnorm", args) }
    pub mod r#batchnorm { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.batchnorm", args) } }
    /// Native Mimir.Layers.batchnorm1d(...).
    pub fn r#batchnorm1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.batchnorm1d", args) }
    pub mod r#batchnorm1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.batchnorm1d", args) } }
    /// Native Mimir.Layers.batchnorm2d(...).
    pub fn r#batchnorm2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.batchnorm2d", args) }
    pub mod r#batchnorm2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.batchnorm2d", args) } }
    /// Native Mimir.Layers.bilinear(...).
    pub fn r#bilinear(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.bilinear", args) }
    pub mod r#bilinear { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.bilinear", args) } }
    /// Native Mimir.Layers.by_type(layer_type).
    pub fn r#by_type(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.by_type", args) }
    pub mod r#by_type { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.by_type", args) } }
    /// Native Mimir.Layers.causaldepthwiseconv1d(...).
    pub fn r#causaldepthwiseconv1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.causaldepthwiseconv1d", args) }
    pub mod r#causaldepthwiseconv1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.causaldepthwiseconv1d", args) } }
    /// Native Mimir.Layers.chunk(...).
    pub fn r#chunk(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.chunk", args) }
    pub mod r#chunk { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.chunk", args) } }
    /// Native Mimir.Layers.concat(...).
    pub fn r#concat(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.concat", args) }
    pub mod r#concat { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.concat", args) } }
    /// Native Mimir.Layers.constant(...).
    pub fn r#constant(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.constant", args) }
    pub mod r#constant { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.constant", args) } }
    /// Native Mimir.Layers.conv1d(...).
    pub fn r#conv1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.conv1d", args) }
    pub mod r#conv1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.conv1d", args) } }
    /// Native Mimir.Layers.conv2d(...).
    pub fn r#conv2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.conv2d", args) }
    pub mod r#conv2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.conv2d", args) } }
    /// Native Mimir.Layers.conv3d(...).
    pub fn r#conv3d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.conv3d", args) }
    pub mod r#conv3d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.conv3d", args) } }
    /// Native Mimir.Layers.conv4d(...).
    pub fn r#conv4d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.conv4d", args) }
    pub mod r#conv4d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.conv4d", args) } }
    /// Native Mimir.Layers.convtranspose2d(...).
    pub fn r#convtranspose2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.convtranspose2d", args) }
    pub mod r#convtranspose2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.convtranspose2d", args) } }
    /// Native Mimir.Layers.cos(...).
    pub fn r#cos(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.cos", args) }
    pub mod r#cos { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.cos", args) } }
    /// Native Mimir.Layers.crossattention(...).
    pub fn r#crossattention(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.crossattention", args) }
    pub mod r#crossattention { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.crossattention", args) } }
    /// Native Mimir.Layers.depthwiseconv2d(...).
    pub fn r#depthwiseconv2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.depthwiseconv2d", args) }
    pub mod r#depthwiseconv2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.depthwiseconv2d", args) } }
    /// Native Mimir.Layers.divide(...).
    pub fn r#divide(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.divide", args) }
    pub mod r#divide { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.divide", args) } }
    /// Native Mimir.Layers.dropout(...).
    pub fn r#dropout(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.dropout", args) }
    pub mod r#dropout { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.dropout", args) } }
    /// Native Mimir.Layers.dropout2d(...).
    pub fn r#dropout2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.dropout2d", args) }
    pub mod r#dropout2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.dropout2d", args) } }
    /// Native Mimir.Layers.embedding(...).
    pub fn r#embedding(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.embedding", args) }
    pub mod r#embedding { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.embedding", args) } }
    /// Native Mimir.Layers.embeddingbag(...).
    pub fn r#embeddingbag(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.embeddingbag", args) }
    pub mod r#embeddingbag { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.embeddingbag", args) } }
    /// Native Mimir.Layers.exp(...).
    pub fn r#exp(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.exp", args) }
    pub mod r#exp { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.exp", args) } }
    /// Native Mimir.Layers.flatten(...).
    pub fn r#flatten(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.flatten", args) }
    pub mod r#flatten { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.flatten", args) } }
    /// Native Mimir.Layers.gateddeltanet(...).
    pub fn r#gateddeltanet(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.gateddeltanet", args) }
    pub mod r#gateddeltanet { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.gateddeltanet", args) } }
    /// Native Mimir.Layers.gatedqueryattention(...).
    pub fn r#gatedqueryattention(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.gatedqueryattention", args) }
    pub mod r#gatedqueryattention { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.gatedqueryattention", args) } }
    /// Native Mimir.Layers.geglu(...).
    pub fn r#geglu(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.geglu", args) }
    pub mod r#geglu { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.geglu", args) } }
    /// Native Mimir.Layers.gelu(...).
    pub fn r#gelu(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.gelu", args) }
    pub mod r#gelu { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.gelu", args) } }
    /// Native Mimir.Layers.globalavgpool2d(...).
    pub fn r#globalavgpool2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.globalavgpool2d", args) }
    pub mod r#globalavgpool2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.globalavgpool2d", args) } }
    /// Native Mimir.Layers.groupnorm(...).
    pub fn r#groupnorm(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.groupnorm", args) }
    pub mod r#groupnorm { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.groupnorm", args) } }
    /// Native Mimir.Layers.gru(...).
    pub fn r#gru(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.gru", args) }
    pub mod r#gru { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.gru", args) } }
    /// Native Mimir.Layers.hardsigmoid(...).
    pub fn r#hardsigmoid(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.hardsigmoid", args) }
    pub mod r#hardsigmoid { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.hardsigmoid", args) } }
    /// Native Mimir.Layers.hardswish(...).
    pub fn r#hardswish(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.hardswish", args) }
    pub mod r#hardswish { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.hardswish", args) } }
    /// Native Mimir.Layers.identity(...).
    pub fn r#identity(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.identity", args) }
    pub mod r#identity { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.identity", args) } }
    /// Native Mimir.Layers.instancenorm2d(...).
    pub fn r#instancenorm2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.instancenorm2d", args) }
    pub mod r#instancenorm2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.instancenorm2d", args) } }
    /// Native Mimir.Layers.lambda(...).
    pub fn r#lambda(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.lambda", args) }
    pub mod r#lambda { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.lambda", args) } }
    /// Native Mimir.Layers.layernorm(...).
    pub fn r#layernorm(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.layernorm", args) }
    pub mod r#layernorm { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.layernorm", args) } }
    /// Native Mimir.Layers.leakyrelu(...).
    pub fn r#leakyrelu(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.leakyrelu", args) }
    pub mod r#leakyrelu { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.leakyrelu", args) } }
    /// Native Mimir.Layers.linear(...).
    pub fn r#linear(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.linear", args) }
    pub mod r#linear { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.linear", args) } }
    /// Native Mimir.Layers.logabs(...).
    pub fn r#logabs(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.logabs", args) }
    pub mod r#logabs { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.logabs", args) } }
    /// Native Mimir.Layers.logsoftmax(...).
    pub fn r#logsoftmax(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.logsoftmax", args) }
    pub mod r#logsoftmax { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.logsoftmax", args) } }
    /// Native Mimir.Layers.lowertriangular(...).
    pub fn r#lowertriangular(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.lowertriangular", args) }
    pub mod r#lowertriangular { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.lowertriangular", args) } }
    /// Native Mimir.Layers.lstm(...).
    pub fn r#lstm(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.lstm", args) }
    pub mod r#lstm { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.lstm", args) } }
    /// Native Mimir.Layers.matmul(...).
    pub fn r#matmul(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.matmul", args) }
    pub mod r#matmul { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.matmul", args) } }
    /// Native Mimir.Layers.maximum(...).
    pub fn r#maximum(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.maximum", args) }
    pub mod r#maximum { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.maximum", args) } }
    /// Native Mimir.Layers.maxpool1d(...).
    pub fn r#maxpool1d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.maxpool1d", args) }
    pub mod r#maxpool1d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.maxpool1d", args) } }
    /// Native Mimir.Layers.maxpool2d(...).
    pub fn r#maxpool2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.maxpool2d", args) }
    pub mod r#maxpool2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.maxpool2d", args) } }
    /// Native Mimir.Layers.minimum(...).
    pub fn r#minimum(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.minimum", args) }
    pub mod r#minimum { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.minimum", args) } }
    /// Native Mimir.Layers.mish(...).
    pub fn r#mish(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.mish", args) }
    pub mod r#mish { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.mish", args) } }
    /// Native Mimir.Layers.multiheadattention(...).
    pub fn r#multiheadattention(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.multiheadattention", args) }
    pub mod r#multiheadattention { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.multiheadattention", args) } }
    /// Native Mimir.Layers.multiply(...).
    pub fn r#multiply(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.multiply", args) }
    pub mod r#multiply { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.multiply", args) } }
    /// Native Mimir.Layers.nms(...).
    pub fn r#nms(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.nms", args) }
    pub mod r#nms { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.nms", args) } }
    /// Native Mimir.Layers.patchembed(...).
    pub fn r#patchembed(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.patchembed", args) }
    pub mod r#patchembed { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.patchembed", args) } }
    /// Native Mimir.Layers.permute(...).
    pub fn r#permute(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.permute", args) }
    pub mod r#permute { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.permute", args) } }
    /// Native Mimir.Layers.pixelshuffle(...).
    pub fn r#pixelshuffle(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.pixelshuffle", args) }
    pub mod r#pixelshuffle { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.pixelshuffle", args) } }
    /// Native Mimir.Layers.reciprocalnonan(...).
    pub fn r#reciprocalnonan(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.reciprocalnonan", args) }
    pub mod r#reciprocalnonan { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.reciprocalnonan", args) } }
    /// Native Mimir.Layers.reducemax(...).
    pub fn r#reducemax(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.reducemax", args) }
    pub mod r#reducemax { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.reducemax", args) } }
    /// Native Mimir.Layers.reducemean(...).
    pub fn r#reducemean(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.reducemean", args) }
    pub mod r#reducemean { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.reducemean", args) } }
    /// Native Mimir.Layers.reducemin(...).
    pub fn r#reducemin(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.reducemin", args) }
    pub mod r#reducemin { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.reducemin", args) } }
    /// Native Mimir.Layers.reduceprod(...).
    pub fn r#reduceprod(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.reduceprod", args) }
    pub mod r#reduceprod { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.reduceprod", args) } }
    /// Native Mimir.Layers.reducesum(...).
    pub fn r#reducesum(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.reducesum", args) }
    pub mod r#reducesum { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.reducesum", args) } }
    /// Native Mimir.Layers.reflectionpad2d(...).
    pub fn r#reflectionpad2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.reflectionpad2d", args) }
    pub mod r#reflectionpad2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.reflectionpad2d", args) } }
    /// Native Mimir.Layers.relu(...).
    pub fn r#relu(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.relu", args) }
    pub mod r#relu { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.relu", args) } }
    /// Native Mimir.Layers.reparameterize(...).
    pub fn r#reparameterize(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.reparameterize", args) }
    pub mod r#reparameterize { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.reparameterize", args) } }
    /// Native Mimir.Layers.replicationpad2d(...).
    pub fn r#replicationpad2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.replicationpad2d", args) }
    pub mod r#replicationpad2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.replicationpad2d", args) } }
    /// Native Mimir.Layers.reshape(...).
    pub fn r#reshape(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.reshape", args) }
    pub mod r#reshape { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.reshape", args) } }
    /// Native Mimir.Layers.rmsnorm(...).
    pub fn r#rmsnorm(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.rmsnorm", args) }
    pub mod r#rmsnorm { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.rmsnorm", args) } }
    /// Native Mimir.Layers.rnn(...).
    pub fn r#rnn(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.rnn", args) }
    pub mod r#rnn { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.rnn", args) } }
    /// Native Mimir.Layers.selfattention(...).
    pub fn r#selfattention(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.selfattention", args) }
    pub mod r#selfattention { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.selfattention", args) } }
    /// Native Mimir.Layers.sigmoid(...).
    pub fn r#sigmoid(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.sigmoid", args) }
    pub mod r#sigmoid { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.sigmoid", args) } }
    /// Native Mimir.Layers.sign(...).
    pub fn r#sign(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.sign", args) }
    pub mod r#sign { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.sign", args) } }
    /// Native Mimir.Layers.silu(...).
    pub fn r#silu(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.silu", args) }
    pub mod r#silu { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.silu", args) } }
    /// Native Mimir.Layers.sin(...).
    pub fn r#sin(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.sin", args) }
    pub mod r#sin { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.sin", args) } }
    /// Native Mimir.Layers.softmax(...).
    pub fn r#softmax(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.softmax", args) }
    pub mod r#softmax { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.softmax", args) } }
    /// Native Mimir.Layers.softplus(...).
    pub fn r#softplus(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.softplus", args) }
    pub mod r#softplus { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.softplus", args) } }
    /// Native Mimir.Layers.split(...).
    pub fn r#split(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.split", args) }
    pub mod r#split { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.split", args) } }
    /// Native Mimir.Layers.sqrtabs(...).
    pub fn r#sqrtabs(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.sqrtabs", args) }
    pub mod r#sqrtabs { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.sqrtabs", args) } }
    /// Native Mimir.Layers.square(...).
    pub fn r#square(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.square", args) }
    pub mod r#square { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.square", args) } }
    /// Native Mimir.Layers.squaredrelu(...).
    pub fn r#squaredrelu(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.squaredrelu", args) }
    pub mod r#squaredrelu { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.squaredrelu", args) } }
    /// Native Mimir.Layers.squeeze(...).
    pub fn r#squeeze(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.squeeze", args) }
    pub mod r#squeeze { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.squeeze", args) } }
    /// Native Mimir.Layers.stack(...).
    pub fn r#stack(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.stack", args) }
    pub mod r#stack { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.stack", args) } }
    /// Native Mimir.Layers.subtract(...).
    pub fn r#subtract(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.subtract", args) }
    pub mod r#subtract { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.subtract", args) } }
    /// Native Mimir.Layers.swiglu(...).
    pub fn r#swiglu(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.swiglu", args) }
    pub mod r#swiglu { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.swiglu", args) } }
    /// Native Mimir.Layers.tanh(...).
    pub fn r#tanh(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.tanh", args) }
    pub mod r#tanh { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.tanh", args) } }
    /// Native Mimir.Layers.tokenmeanpool(...).
    pub fn r#tokenmeanpool(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.tokenmeanpool", args) }
    pub mod r#tokenmeanpool { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.tokenmeanpool", args) } }
    /// Native Mimir.Layers.transpose(...).
    pub fn r#transpose(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.transpose", args) }
    pub mod r#transpose { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.transpose", args) } }
    /// Native Mimir.Layers.unsqueeze(...).
    pub fn r#unsqueeze(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.unsqueeze", args) }
    pub mod r#unsqueeze { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.unsqueeze", args) } }
    /// Native Mimir.Layers.upsamplebicubic(...).
    pub fn r#upsamplebicubic(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.upsamplebicubic", args) }
    pub mod r#upsamplebicubic { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.upsamplebicubic", args) } }
    /// Native Mimir.Layers.upsamplebilinear(...).
    pub fn r#upsamplebilinear(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.upsamplebilinear", args) }
    pub mod r#upsamplebilinear { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.upsamplebilinear", args) } }
    /// Native Mimir.Layers.upsamplenearest(...).
    pub fn r#upsamplenearest(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.upsamplenearest", args) }
    pub mod r#upsamplenearest { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.upsamplenearest", args) } }
    /// Native Mimir.Layers.view(...).
    pub fn r#view(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.view", args) }
    pub mod r#view { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.view", args) } }
    /// Native Mimir.Layers.zeropad2d(...).
    pub fn r#zeropad2d(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Layers.zeropad2d", args) }
    pub mod r#zeropad2d { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Layers.zeropad2d", args) } }
}
#[allow(non_snake_case)] pub mod Memory {
    /// Native Mimir.Memory.clear().
    pub fn r#clear(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.clear", args) }
    pub mod r#clear { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.clear", args) } }
    /// Native Mimir.Memory.config(cfg).
    pub fn r#config(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.config", args) }
    pub mod r#config { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.config", args) } }
    /// Native Mimir.Memory.getStats().
    pub fn r#getStats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.getStats", args) }
    pub mod r#getStats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.getStats", args) } }
    /// Native Mimir.Memory.getUsage().
    pub fn r#getUsage(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.getUsage", args) }
    pub mod r#getUsage { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.getUsage", args) } }
    /// Native Mimir.Memory.get_stats().
    pub fn r#get_stats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.get_stats", args) }
    pub mod r#get_stats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.get_stats", args) } }
    /// Native Mimir.Memory.get_usage().
    pub fn r#get_usage(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.get_usage", args) }
    pub mod r#get_usage { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.get_usage", args) } }
    /// Native Mimir.Memory.printStats().
    pub fn r#printStats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.printStats", args) }
    pub mod r#printStats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.printStats", args) } }
    /// Native Mimir.Memory.print_stats().
    pub fn r#print_stats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.print_stats", args) }
    pub mod r#print_stats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.print_stats", args) } }
    /// Native Mimir.Memory.setLimit(limit_mb).
    pub fn r#setLimit(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.setLimit", args) }
    pub mod r#setLimit { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.setLimit", args) } }
    /// Native Mimir.Memory.set_limit(limit_mb).
    pub fn r#set_limit(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Memory.set_limit", args) }
    pub mod r#set_limit { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Memory.set_limit", args) } }
}
#[allow(non_snake_case)] pub mod MemoryGuard {
    /// Native Mimir.MemoryGuard.getCurrentUsage().
    pub fn r#getCurrentUsage(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("MemoryGuard.getCurrentUsage", args) }
    pub mod r#getCurrentUsage { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("MemoryGuard.getCurrentUsage", args) } }
    /// Native Mimir.MemoryGuard.getLimit().
    pub fn r#getLimit(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("MemoryGuard.getLimit", args) }
    pub mod r#getLimit { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("MemoryGuard.getLimit", args) } }
    /// Native Mimir.MemoryGuard.getPeakUsage().
    pub fn r#getPeakUsage(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("MemoryGuard.getPeakUsage", args) }
    pub mod r#getPeakUsage { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("MemoryGuard.getPeakUsage", args) } }
    /// Native Mimir.MemoryGuard.getStats().
    pub fn r#getStats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("MemoryGuard.getStats", args) }
    pub mod r#getStats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("MemoryGuard.getStats", args) } }
    /// Native Mimir.MemoryGuard.printStats().
    pub fn r#printStats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("MemoryGuard.printStats", args) }
    pub mod r#printStats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("MemoryGuard.printStats", args) } }
    /// Native Mimir.MemoryGuard.reset().
    pub fn r#reset(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("MemoryGuard.reset", args) }
    pub mod r#reset { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("MemoryGuard.reset", args) } }
    /// Native Mimir.MemoryGuard.setLimit(limit).
    pub fn r#setLimit(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("MemoryGuard.setLimit", args) }
    pub mod r#setLimit { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("MemoryGuard.setLimit", args) } }
}
#[allow(non_snake_case)] pub mod Model {
    /// Native Mimir.Model.adapter_info().
    pub fn r#adapter_info(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.adapter_info", args) }
    pub mod r#adapter_info { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.adapter_info", args) } }
    /// Native Mimir.Model.allocate_params().
    pub fn r#allocate_params(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.allocate_params", args) }
    pub mod r#allocate_params { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.allocate_params", args) } }
    /// Native Mimir.Model.backward(loss_gradient).
    pub fn r#backward(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.backward", args) }
    pub mod r#backward { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.backward", args) } }
    /// Native Mimir.Model.build().
    pub fn r#build(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.build", args) }
    pub mod r#build { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.build", args) } }
    /// Native Mimir.Model.causal_lm_chat(message, memory_path, options).
    pub fn r#causal_lm_chat(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.causal_lm_chat", args) }
    pub mod r#causal_lm_chat { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.causal_lm_chat", args) } }
    /// Native Mimir.Model.causal_lm_generate(prompt, options).
    pub fn r#causal_lm_generate(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.causal_lm_generate", args) }
    pub mod r#causal_lm_generate { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.causal_lm_generate", args) } }
    /// Native Mimir.Model.causal_lm_memory_size(memory_path).
    pub fn r#causal_lm_memory_size(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.causal_lm_memory_size", args) }
    pub mod r#causal_lm_memory_size { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.causal_lm_memory_size", args) } }
    /// Native Mimir.Model.causal_lm_prepare_corpus(corpus_path, tokenizer_path, bpe_merges, seed).
    pub fn r#causal_lm_prepare_corpus(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.causal_lm_prepare_corpus", args) }
    pub mod r#causal_lm_prepare_corpus { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.causal_lm_prepare_corpus", args) } }
    /// Native Mimir.Model.causal_lm_reset_memory(memory_path).
    pub fn r#causal_lm_reset_memory(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.causal_lm_reset_memory", args) }
    pub mod r#causal_lm_reset_memory { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.causal_lm_reset_memory", args) } }
    /// Native Mimir.Model.causal_lm_train(steps, learning_rate, seed).
    pub fn r#causal_lm_train(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.causal_lm_train", args) }
    pub mod r#causal_lm_train { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.causal_lm_train", args) } }
    /// Native Mimir.Model.clear_layers().
    pub fn r#clear_layers(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.clear_layers", args) }
    pub mod r#clear_layers { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.clear_layers", args) } }
    /// Native Mimir.Model.conditioning_prompt(caption, annotation).
    pub fn r#conditioning_prompt(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.conditioning_prompt", args) }
    pub mod r#conditioning_prompt { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.conditioning_prompt", args) } }
    /// Native Mimir.Model.create(model_type, config).
    pub fn r#create(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.create", args) }
    pub mod r#create { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.create", args) } }
    /// Native Mimir.Model.create_adapter(options).
    pub fn r#create_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.create_adapter", args) }
    pub mod r#create_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.create_adapter", args) } }
    /// Native Mimir.Model.create_empty(model_type, config).
    pub fn r#create_empty(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.create_empty", args) }
    pub mod r#create_empty { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.create_empty", args) } }
    /// Native Mimir.Model.create_from_config(cfg).
    pub fn r#create_from_config(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.create_from_config", args) }
    pub mod r#create_from_config { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.create_from_config", args) } }
    /// Native Mimir.Model.create_from_graph(descriptor).
    pub fn r#create_from_graph(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.create_from_graph", args) }
    pub mod r#create_from_graph { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.create_from_graph", args) } }
    /// Native Mimir.Model.dtype(dtype).
    pub fn r#dtype(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.dtype", args) }
    pub mod r#dtype { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.dtype", args) } }
    /// Native Mimir.Model.forward(input, training).
    pub fn r#forward(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.forward", args) }
    pub mod r#forward { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.forward", args) } }
    /// Native Mimir.Model.get_config().
    pub fn r#get_config(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.get_config", args) }
    pub mod r#get_config { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.get_config", args) } }
    /// Native Mimir.Model.get_gradients().
    pub fn r#get_gradients(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.get_gradients", args) }
    pub mod r#get_gradients { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.get_gradients", args) } }
    /// Native Mimir.Model.get_layers().
    pub fn r#get_layers(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.get_layers", args) }
    pub mod r#get_layers { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.get_layers", args) } }
    /// Native Mimir.Model.hardware_caps().
    pub fn r#hardware_caps(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.hardware_caps", args) }
    pub mod r#hardware_caps { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.hardware_caps", args) } }
    /// Native Mimir.Model.infer(input).
    pub fn r#infer(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.infer", args) }
    pub mod r#infer { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.infer", args) } }
    /// Native Mimir.Model.init_weights(init, seed).
    pub fn r#init_weights(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.init_weights", args) }
    pub mod r#init_weights { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.init_weights", args) } }
    /// Native Mimir.Model.instance_id().
    pub fn r#instance_id(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.instance_id", args) }
    pub mod r#instance_id { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.instance_id", args) } }
    /// Native Mimir.Model.load(dir).
    pub fn r#load(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.load", args) }
    pub mod r#load { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.load", args) } }
    /// Native Mimir.Model.load_adapter(path, options).
    pub fn r#load_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.load_adapter", args) }
    pub mod r#load_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.load_adapter", args) } }
    /// Native Mimir.Model.lumen_add_vae_calibration_image(image).
    pub fn r#lumen_add_vae_calibration_image(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.lumen_add_vae_calibration_image", args) }
    pub mod r#lumen_add_vae_calibration_image { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.lumen_add_vae_calibration_image", args) } }
    /// Native Mimir.Model.lumen_begin_vae_calibration().
    pub fn r#lumen_begin_vae_calibration(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.lumen_begin_vae_calibration", args) }
    pub mod r#lumen_begin_vae_calibration { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.lumen_begin_vae_calibration", args) } }
    /// Native Mimir.Model.lumen_finish_vae_calibration().
    pub fn r#lumen_finish_vae_calibration(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.lumen_finish_vae_calibration", args) }
    pub mod r#lumen_finish_vae_calibration { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.lumen_finish_vae_calibration", args) } }
    /// Native Mimir.Model.lumen_text2img(prompt, seed, steps, guidance, sampling).
    pub fn r#lumen_text2img(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.lumen_text2img", args) }
    pub mod r#lumen_text2img { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.lumen_text2img", args) } }
    /// Native Mimir.Model.lumen_train_step(image, prompt, seed, learning_rate, optimizer, monitor).
    pub fn r#lumen_train_step(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.lumen_train_step", args) }
    pub mod r#lumen_train_step { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.lumen_train_step", args) } }
    /// Native Mimir.Model.lumen_validate_step(image, prompt, seed, options).
    pub fn r#lumen_validate_step(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.lumen_validate_step", args) }
    pub mod r#lumen_validate_step { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.lumen_validate_step", args) } }
    /// Native Mimir.Model.merge_adapter().
    pub fn r#merge_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.merge_adapter", args) }
    pub mod r#merge_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.merge_adapter", args) } }
    /// Native Mimir.Model.optimizer_step(learning_rate, opt_type).
    pub fn r#optimizer_step(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.optimizer_step", args) }
    pub mod r#optimizer_step { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.optimizer_step", args) } }
    /// Native Mimir.Model.push_layer(name, layer_type, params_count, params).
    pub fn r#push_layer(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.push_layer", args) }
    pub mod r#push_layer { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.push_layer", args) } }
    /// Native Mimir.Model.runtime_ops().
    pub fn r#runtime_ops(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.runtime_ops", args) }
    pub mod r#runtime_ops { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.runtime_ops", args) } }
    /// Native Mimir.Model.save(dir).
    pub fn r#save(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.save", args) }
    pub mod r#save { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.save", args) } }
    /// Native Mimir.Model.save_adapter(path, options).
    pub fn r#save_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.save_adapter", args) }
    pub mod r#save_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.save_adapter", args) } }
    /// Native Mimir.Model.set_autocast(dtype).
    pub fn r#set_autocast(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.set_autocast", args) }
    pub mod r#set_autocast { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.set_autocast", args) } }
    /// Native Mimir.Model.set_hardware(enable).
    pub fn r#set_hardware(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.set_hardware", args) }
    pub mod r#set_hardware { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.set_hardware", args) } }
    /// Native Mimir.Model.set_layer_io(layer_name, inputs, output).
    pub fn r#set_layer_io(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.set_layer_io", args) }
    pub mod r#set_layer_io { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.set_layer_io", args) } }
    /// Native Mimir.Model.total_params().
    pub fn r#total_params(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.total_params", args) }
    pub mod r#total_params { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.total_params", args) } }
    /// Native Mimir.Model.train(epochs, learning_rate).
    pub fn r#train(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.train", args) }
    pub mod r#train { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.train", args) } }
    /// Native Mimir.Model.unload_adapter().
    pub fn r#unload_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.unload_adapter", args) }
    pub mod r#unload_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.unload_adapter", args) } }
    /// Native Mimir.Model.vision_train_step(input, target, options).
    pub fn r#vision_train_step(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.vision_train_step", args) }
    pub mod r#vision_train_step { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.vision_train_step", args) } }
    /// Native Mimir.Model.zero_grads().
    pub fn r#zero_grads(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Model.zero_grads", args) }
    pub mod r#zero_grads { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Model.zero_grads", args) } }
}
#[allow(non_snake_case)] pub mod Sampling {
    /// Native Mimir.Sampling.catalog().
    pub fn r#catalog(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Sampling.catalog", args) }
    pub mod r#catalog { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Sampling.catalog", args) } }
    /// Native Mimir.Sampling.configure(overrides).
    pub fn r#configure(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Sampling.configure", args) }
    pub mod r#configure { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Sampling.configure", args) } }
    /// Native Mimir.Sampling.schedule(options, vp).
    pub fn r#schedule(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Sampling.schedule", args) }
    pub mod r#schedule { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Sampling.schedule", args) } }
    /// Native Mimir.Sampling.select(model_config, overrides).
    pub fn r#select(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Sampling.select", args) }
    pub mod r#select { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Sampling.select", args) } }
}
#[allow(non_snake_case)] pub mod Serialization {
    /// Native Mimir.Serialization.detect_format(path).
    pub fn r#detect_format(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Serialization.detect_format", args) }
    pub mod r#detect_format { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Serialization.detect_format", args) } }
    /// Native Mimir.Serialization.export_mpk(path, options).
    pub fn r#export_mpk(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Serialization.export_mpk", args) }
    pub mod r#export_mpk { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Serialization.export_mpk", args) } }
    /// Native Mimir.Serialization.load(path, format, options).
    pub fn r#load(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Serialization.load", args) }
    pub mod r#load { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Serialization.load", args) } }
    /// Native Mimir.Serialization.save(path, format, options).
    pub fn r#save(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Serialization.save", args) }
    pub mod r#save { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Serialization.save", args) } }
    /// Native Mimir.Serialization.save_enhanced_debug(path, options).
    pub fn r#save_enhanced_debug(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Serialization.save_enhanced_debug", args) }
    pub mod r#save_enhanced_debug { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Serialization.save_enhanced_debug", args) } }
}
#[allow(non_snake_case)] pub mod Tokenizer {
    /// Native Mimir.Tokenizer.add_token(token).
    pub fn r#add_token(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.add_token", args) }
    pub mod r#add_token { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.add_token", args) } }
    /// Native Mimir.Tokenizer.analyze_text(text).
    pub fn r#analyze_text(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.analyze_text", args) }
    pub mod r#analyze_text { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.analyze_text", args) } }
    /// Native Mimir.Tokenizer.batch_tokenize(texts).
    pub fn r#batch_tokenize(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.batch_tokenize", args) }
    pub mod r#batch_tokenize { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.batch_tokenize", args) } }
    /// Native Mimir.Tokenizer.bpe_merge_count().
    pub fn r#bpe_merge_count(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.bpe_merge_count", args) }
    pub mod r#bpe_merge_count { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.bpe_merge_count", args) } }
    /// Native Mimir.Tokenizer.create(max_vocab).
    pub fn r#create(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.create", args) }
    pub mod r#create { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.create", args) } }
    /// Native Mimir.Tokenizer.detokenize(tokens).
    pub fn r#detokenize(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.detokenize", args) }
    pub mod r#detokenize { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.detokenize", args) } }
    /// Native Mimir.Tokenizer.ensure_vocab_from_text(text).
    pub fn r#ensure_vocab_from_text(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.ensure_vocab_from_text", args) }
    pub mod r#ensure_vocab_from_text { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.ensure_vocab_from_text", args) } }
    /// Native Mimir.Tokenizer.extract_keywords(text, top_k).
    pub fn r#extract_keywords(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.extract_keywords", args) }
    pub mod r#extract_keywords { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.extract_keywords", args) } }
    /// Native Mimir.Tokenizer.get_frequencies().
    pub fn r#get_frequencies(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.get_frequencies", args) }
    pub mod r#get_frequencies { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.get_frequencies", args) } }
    /// Native Mimir.Tokenizer.get_max_vocab().
    pub fn r#get_max_vocab(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.get_max_vocab", args) }
    pub mod r#get_max_vocab { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.get_max_vocab", args) } }
    /// Native Mimir.Tokenizer.get_token_by_id(id).
    pub fn r#get_token_by_id(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.get_token_by_id", args) }
    pub mod r#get_token_by_id { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.get_token_by_id", args) } }
    /// Native Mimir.Tokenizer.learn_bpe(corpus, num_merges).
    pub fn r#learn_bpe(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.learn_bpe", args) }
    pub mod r#learn_bpe { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.learn_bpe", args) } }
    /// Native Mimir.Tokenizer.load(path).
    pub fn r#load(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.load", args) }
    pub mod r#load { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.load", args) } }
    /// Native Mimir.Tokenizer.mag_id().
    pub fn r#mag_id(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.mag_id", args) }
    pub mod r#mag_id { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.mag_id", args) } }
    /// Native Mimir.Tokenizer.mod_id().
    pub fn r#mod_id(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.mod_id", args) }
    pub mod r#mod_id { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.mod_id", args) } }
    /// Native Mimir.Tokenizer.pad_id().
    pub fn r#pad_id(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.pad_id", args) }
    pub mod r#pad_id { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.pad_id", args) } }
    /// Native Mimir.Tokenizer.pad_sequence(tokens, max_length, pad_id).
    pub fn r#pad_sequence(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.pad_sequence", args) }
    pub mod r#pad_sequence { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.pad_sequence", args) } }
    /// Native Mimir.Tokenizer.print_stats().
    pub fn r#print_stats(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.print_stats", args) }
    pub mod r#print_stats { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.print_stats", args) } }
    /// Native Mimir.Tokenizer.save(path).
    pub fn r#save(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.save", args) }
    pub mod r#save { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.save", args) } }
    /// Native Mimir.Tokenizer.seq_id().
    pub fn r#seq_id(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.seq_id", args) }
    pub mod r#seq_id { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.seq_id", args) } }
    /// Native Mimir.Tokenizer.set_max_length(max_length).
    pub fn r#set_max_length(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.set_max_length", args) }
    pub mod r#set_max_length { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.set_max_length", args) } }
    /// Native Mimir.Tokenizer.set_max_vocab(max_vocab).
    pub fn r#set_max_vocab(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.set_max_vocab", args) }
    pub mod r#set_max_vocab { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.set_max_vocab", args) } }
    /// Native Mimir.Tokenizer.tokenize(text, mode).
    pub fn r#tokenize(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.tokenize", args) }
    pub mod r#tokenize { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.tokenize", args) } }
    /// Native Mimir.Tokenizer.tokenize_bpe(text).
    pub fn r#tokenize_bpe(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.tokenize_bpe", args) }
    pub mod r#tokenize_bpe { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.tokenize_bpe", args) } }
    /// Native Mimir.Tokenizer.tokenize_ensure(text).
    pub fn r#tokenize_ensure(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.tokenize_ensure", args) }
    pub mod r#tokenize_ensure { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.tokenize_ensure", args) } }
    /// Native Mimir.Tokenizer.unk_id().
    pub fn r#unk_id(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.unk_id", args) }
    pub mod r#unk_id { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.unk_id", args) } }
    /// Native Mimir.Tokenizer.vocab_size().
    pub fn r#vocab_size(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Tokenizer.vocab_size", args) }
    pub mod r#vocab_size { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Tokenizer.vocab_size", args) } }
}
#[allow(non_snake_case)] pub mod Viz {
    /// Native Mimir.Viz.add_image(pixels, width, height, channels, prompt).
    pub fn r#add_image(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.add_image", args) }
    pub mod r#add_image { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.add_image", args) } }
    /// Native Mimir.Viz.add_loss_point(loss).
    pub fn r#add_loss_point(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.add_loss_point", args) }
    pub mod r#add_loss_point { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.add_loss_point", args) } }
    /// Native Mimir.Viz.backend().
    pub fn r#backend(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.backend", args) }
    pub mod r#backend { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.backend", args) } }
    /// Native Mimir.Viz.clear().
    pub fn r#clear(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.clear", args) }
    pub mod r#clear { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.clear", args) } }
    /// Native Mimir.Viz.configure(scene).
    pub fn r#configure(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.configure", args) }
    pub mod r#configure { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.configure", args) } }
    /// Native Mimir.Viz.create(config).
    pub fn r#create(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.create", args) }
    pub mod r#create { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.create", args) } }
    /// Native Mimir.Viz.initialize().
    pub fn r#initialize(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.initialize", args) }
    pub mod r#initialize { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.initialize", args) } }
    /// Native Mimir.Viz.is_open().
    pub fn r#is_open(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.is_open", args) }
    pub mod r#is_open { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.is_open", args) } }
    /// Native Mimir.Viz.poll_events(timeout_ms).
    pub fn r#poll_events(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.poll_events", args) }
    pub mod r#poll_events { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.poll_events", args) } }
    /// Native Mimir.Viz.process_events().
    pub fn r#process_events(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.process_events", args) }
    pub mod r#process_events { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.process_events", args) } }
    /// Native Mimir.Viz.save_loss_history(path).
    pub fn r#save_loss_history(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.save_loss_history", args) }
    pub mod r#save_loss_history { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.save_loss_history", args) } }
    /// Native Mimir.Viz.set_detection_threshold(threshold).
    pub fn r#set_detection_threshold(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.set_detection_threshold", args) }
    pub mod r#set_detection_threshold { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.set_detection_threshold", args) } }
    /// Native Mimir.Viz.set_detections(detections, target).
    pub fn r#set_detections(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.set_detections", args) }
    pub mod r#set_detections { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.set_detections", args) } }
    /// Native Mimir.Viz.set_enabled(enabled).
    pub fn r#set_enabled(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.set_enabled", args) }
    pub mod r#set_enabled { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.set_enabled", args) } }
    /// Native Mimir.Viz.set_validation(state).
    pub fn r#set_validation(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.set_validation", args) }
    pub mod r#set_validation { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.set_validation", args) } }
    /// Native Mimir.Viz.show_detections(enabled).
    pub fn r#show_detections(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.show_detections", args) }
    pub mod r#show_detections { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.show_detections", args) } }
    /// Native Mimir.Viz.update().
    pub fn r#update(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.update", args) }
    pub mod r#update { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.update", args) } }
    /// Native Mimir.Viz.update_metrics(metrics).
    pub fn r#update_metrics(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.update_metrics", args) }
    pub mod r#update_metrics { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.update_metrics", args) } }
    /// Native Mimir.Viz.validation_enabled().
    pub fn r#validation_enabled(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("Viz.validation_enabled", args) }
    pub mod r#validation_enabled { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("Viz.validation_enabled", args) } }
}
#[allow(non_snake_case)] pub mod model {
    /// Native Mimir.model.adapter_info(...).
    pub fn r#adapter_info(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.adapter_info", args) }
    pub mod r#adapter_info { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.adapter_info", args) } }
    /// Native Mimir.model.allocate_params(...).
    pub fn r#allocate_params(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.allocate_params", args) }
    pub mod r#allocate_params { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.allocate_params", args) } }
    /// Native Mimir.model.backward(...).
    pub fn r#backward(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.backward", args) }
    pub mod r#backward { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.backward", args) } }
    /// Native Mimir.model.build(...).
    pub fn r#build(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.build", args) }
    pub mod r#build { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.build", args) } }
    /// Native Mimir.model.causal_lm_chat(...).
    pub fn r#causal_lm_chat(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.causal_lm_chat", args) }
    pub mod r#causal_lm_chat { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.causal_lm_chat", args) } }
    /// Native Mimir.model.causal_lm_generate(...).
    pub fn r#causal_lm_generate(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.causal_lm_generate", args) }
    pub mod r#causal_lm_generate { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.causal_lm_generate", args) } }
    /// Native Mimir.model.causal_lm_memory_size(...).
    pub fn r#causal_lm_memory_size(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.causal_lm_memory_size", args) }
    pub mod r#causal_lm_memory_size { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.causal_lm_memory_size", args) } }
    /// Native Mimir.model.causal_lm_prepare_corpus(...).
    pub fn r#causal_lm_prepare_corpus(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.causal_lm_prepare_corpus", args) }
    pub mod r#causal_lm_prepare_corpus { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.causal_lm_prepare_corpus", args) } }
    /// Native Mimir.model.causal_lm_reset_memory(...).
    pub fn r#causal_lm_reset_memory(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.causal_lm_reset_memory", args) }
    pub mod r#causal_lm_reset_memory { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.causal_lm_reset_memory", args) } }
    /// Native Mimir.model.causal_lm_train(...).
    pub fn r#causal_lm_train(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.causal_lm_train", args) }
    pub mod r#causal_lm_train { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.causal_lm_train", args) } }
    /// Native Mimir.model.clear_layers(...).
    pub fn r#clear_layers(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.clear_layers", args) }
    pub mod r#clear_layers { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.clear_layers", args) } }
    /// Native Mimir.model.conditioning_prompt(...).
    pub fn r#conditioning_prompt(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.conditioning_prompt", args) }
    pub mod r#conditioning_prompt { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.conditioning_prompt", args) } }
    /// Native Mimir.model.create(...).
    pub fn r#create(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.create", args) }
    pub mod r#create { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.create", args) } }
    /// Native Mimir.model.create_adapter(...).
    pub fn r#create_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.create_adapter", args) }
    pub mod r#create_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.create_adapter", args) } }
    /// Native Mimir.model.create_empty(...).
    pub fn r#create_empty(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.create_empty", args) }
    pub mod r#create_empty { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.create_empty", args) } }
    /// Native Mimir.model.create_from_config(...).
    pub fn r#create_from_config(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.create_from_config", args) }
    pub mod r#create_from_config { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.create_from_config", args) } }
    /// Native Mimir.model.create_from_graph(...).
    pub fn r#create_from_graph(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.create_from_graph", args) }
    pub mod r#create_from_graph { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.create_from_graph", args) } }
    /// Native Mimir.model.dtype(dtype).
    pub fn r#dtype(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.dtype", args) }
    pub mod r#dtype { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.dtype", args) } }
    /// Native Mimir.model.forward(...).
    pub fn r#forward(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.forward", args) }
    pub mod r#forward { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.forward", args) } }
    /// Native Mimir.model.get_config(...).
    pub fn r#get_config(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.get_config", args) }
    pub mod r#get_config { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.get_config", args) } }
    /// Native Mimir.model.get_gradients(...).
    pub fn r#get_gradients(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.get_gradients", args) }
    pub mod r#get_gradients { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.get_gradients", args) } }
    /// Native Mimir.model.get_layers(...).
    pub fn r#get_layers(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.get_layers", args) }
    pub mod r#get_layers { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.get_layers", args) } }
    /// Native Mimir.model.hardware_caps(...).
    pub fn r#hardware_caps(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.hardware_caps", args) }
    pub mod r#hardware_caps { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.hardware_caps", args) } }
    /// Native Mimir.model.infer(...).
    pub fn r#infer(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.infer", args) }
    pub mod r#infer { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.infer", args) } }
    /// Native Mimir.model.init_weights(...).
    pub fn r#init_weights(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.init_weights", args) }
    pub mod r#init_weights { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.init_weights", args) } }
    /// Native Mimir.model.instance_id(...).
    pub fn r#instance_id(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.instance_id", args) }
    pub mod r#instance_id { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.instance_id", args) } }
    /// Native Mimir.model.load(...).
    pub fn r#load(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.load", args) }
    pub mod r#load { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.load", args) } }
    /// Native Mimir.model.load_adapter(...).
    pub fn r#load_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.load_adapter", args) }
    pub mod r#load_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.load_adapter", args) } }
    /// Native Mimir.model.lumen_add_vae_calibration_image(...).
    pub fn r#lumen_add_vae_calibration_image(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.lumen_add_vae_calibration_image", args) }
    pub mod r#lumen_add_vae_calibration_image { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.lumen_add_vae_calibration_image", args) } }
    /// Native Mimir.model.lumen_begin_vae_calibration(...).
    pub fn r#lumen_begin_vae_calibration(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.lumen_begin_vae_calibration", args) }
    pub mod r#lumen_begin_vae_calibration { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.lumen_begin_vae_calibration", args) } }
    /// Native Mimir.model.lumen_finish_vae_calibration(...).
    pub fn r#lumen_finish_vae_calibration(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.lumen_finish_vae_calibration", args) }
    pub mod r#lumen_finish_vae_calibration { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.lumen_finish_vae_calibration", args) } }
    /// Native Mimir.model.lumen_text2img(...).
    pub fn r#lumen_text2img(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.lumen_text2img", args) }
    pub mod r#lumen_text2img { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.lumen_text2img", args) } }
    /// Native Mimir.model.lumen_train_step(...).
    pub fn r#lumen_train_step(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.lumen_train_step", args) }
    pub mod r#lumen_train_step { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.lumen_train_step", args) } }
    /// Native Mimir.model.lumen_validate_step(...).
    pub fn r#lumen_validate_step(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.lumen_validate_step", args) }
    pub mod r#lumen_validate_step { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.lumen_validate_step", args) } }
    /// Native Mimir.model.merge_adapter(...).
    pub fn r#merge_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.merge_adapter", args) }
    pub mod r#merge_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.merge_adapter", args) } }
    /// Native Mimir.model.optimizer_step(...).
    pub fn r#optimizer_step(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.optimizer_step", args) }
    pub mod r#optimizer_step { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.optimizer_step", args) } }
    /// Native Mimir.model.push_layer(...).
    pub fn r#push_layer(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.push_layer", args) }
    pub mod r#push_layer { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.push_layer", args) } }
    /// Native Mimir.model.runtime_ops(...).
    pub fn r#runtime_ops(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.runtime_ops", args) }
    pub mod r#runtime_ops { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.runtime_ops", args) } }
    /// Native Mimir.model.save(...).
    pub fn r#save(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.save", args) }
    pub mod r#save { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.save", args) } }
    /// Native Mimir.model.save_adapter(...).
    pub fn r#save_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.save_adapter", args) }
    pub mod r#save_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.save_adapter", args) } }
    /// Native Mimir.model.set_autocast(...).
    pub fn r#set_autocast(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.set_autocast", args) }
    pub mod r#set_autocast { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.set_autocast", args) } }
    /// Native Mimir.model.set_hardware(...).
    pub fn r#set_hardware(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.set_hardware", args) }
    pub mod r#set_hardware { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.set_hardware", args) } }
    /// Native Mimir.model.set_layer_io(...).
    pub fn r#set_layer_io(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.set_layer_io", args) }
    pub mod r#set_layer_io { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.set_layer_io", args) } }
    /// Native Mimir.model.total_params(...).
    pub fn r#total_params(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.total_params", args) }
    pub mod r#total_params { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.total_params", args) } }
    /// Native Mimir.model.train(...).
    pub fn r#train(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.train", args) }
    pub mod r#train { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.train", args) } }
    /// Native Mimir.model.unload_adapter(...).
    pub fn r#unload_adapter(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.unload_adapter", args) }
    pub mod r#unload_adapter { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.unload_adapter", args) } }
    /// Native Mimir.model.vision_train_step(...).
    pub fn r#vision_train_step(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.vision_train_step", args) }
    pub mod r#vision_train_step { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.vision_train_step", args) } }
    /// Native Mimir.model.zero_grads(...).
    pub fn r#zero_grads(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("model.zero_grads", args) }
    pub mod r#zero_grads { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("model.zero_grads", args) } }
}
pub use Architectures as architectures;
pub use Tokenizer as tokenizer;
pub use Dataset as dataset;
pub use Htop as htop;
pub use Viz as viz;
pub fn log(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("log", args) }
pub mod log { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("log", args) } }
pub fn read_json(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("read_json", args) }
pub mod read_json { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("read_json", args) } }
pub fn write_json(args: &[crate::Value]) -> crate::Result<crate::Value> { crate::call("write_json", args) }
pub mod write_json { pub fn results(args: &[crate::Value]) -> crate::Result<Vec<crate::Value>> { crate::results("write_json", args) } }
#[allow(non_snake_case)] pub mod Mimir { pub use super::*; }
