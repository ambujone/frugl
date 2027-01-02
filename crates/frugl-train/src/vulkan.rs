//! Running the kernels of a step on a graphics card through Vulkan.
//!
//! The kernels are those of `frugl_codegen_wgsl`, as SPIR-V. The driver
//! compiles them, so this needs no compiler and no toolkit: the Vulkan loader
//! that comes with the driver is opened when a step runs.
//!
//! The card holds the arena, of the planned bytes, in one buffer. One that is
//! larger than what the driver gives at once lies in several, see [`Memory`].
//! The arena of the host is only where the caller reads and writes tensors: a
//! tensor that it wrote goes to the card before the next one is written, and
//! then its pages go back to the system. All else that frugl asks of Vulkan is
//! one buffer of [`SHARED`] bytes that everything passes through.

use crate::sys;
use frugl_codegen_wgsl::spirv::BLOCKS;
use frugl_codegen_wgsl::{Dispatch, Wgsl, describe, prelude, spirv};
use frugl_ir::DType;
use frugl_sched::{KernelProgram, Layout};
use std::ffi::{c_char, c_void};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

/// The bytes of the buffer that the host and the card both see. The first
/// [`TABLES`] say where the buffers of each kernel start, and tensors on their
/// way take the rest.
const SHARED: usize = 16 << 20;
const TABLES: usize = 8 << 20;

/// About the most multiply-adds in one submission. Linux and Windows reset a
/// card that works on one for more than a few seconds, and the screen stands
/// still meanwhile. A card with 1 TFLOPS takes 4 ms for this.
const AT_ONCE: u64 = 1 << 31;

/// The most turns of loops that invocations take one after another in one
/// submission, unless one kernel has more. A turn waits for memory, which takes
/// a card about 100 ns, so this is 0.2 s.
const TURNS_AT_ONCE: u64 = 1 << 21;

/// The most turns of one invocation, which no submission can split. Windows
/// resets a card that works on one for two seconds, which these take even at
/// 15 ns a turn.
const MOST_TURNS: u64 = 1 << 27;

/// The most bytes of one buffer of an arena. A driver may count the bytes from
/// the start of a buffer with 32 bits, with or without a sign.
const MOST_AT_ONCE: u64 = 1 << 31;

type Handle = u64;
type Code = i32;

/// The structs of `vulkan_core.h` that the calls below take, with the same
/// names without `Vk`.
mod vk {
    use super::Handle;
    use std::ffi::{c_char, c_void};

    macro_rules! structs {
        ($($name:ident { $($field:ident: $ty:ty),* $(,)? })*) => {
            $(#[repr(C)]
            #[derive(Copy, Clone)]
            pub struct $name { $(pub $field: $ty),* })*
        };
    }

    structs! {
        ApplicationInfo {
            kind: u32, next: *const c_void, name: *const c_char, version: u32,
            engine: *const c_char, engine_version: u32, api: u32,
        }
        InstanceCreateInfo {
            kind: u32, next: *const c_void, flags: u32, app: *const ApplicationInfo,
            layers: u32, layer_names: *const *const c_char,
            extensions: u32, extension_names: *const *const c_char,
        }
        QueueFamily { flags: u32, count: u32, timestamp_bits: u32, granularity: [u32; 3] }
        QueueCreateInfo {
            kind: u32, next: *const c_void, flags: u32, family: u32, count: u32,
            priorities: *const f32,
        }
        DeviceCreateInfo {
            kind: u32, next: *const c_void, flags: u32, queues: u32,
            queue_infos: *const QueueCreateInfo,
            layers: u32, layer_names: *const *const c_char,
            extensions: u32, extension_names: *const *const c_char, features: *const c_void,
        }
        MemoryType { flags: u32, heap: u32 }
        MemoryHeap { size: u64, flags: u32 }
        MemoryProperties {
            types: u32, all_types: [MemoryType; 32], heaps: u32, all_heaps: [MemoryHeap; 16],
        }
        BufferCreateInfo {
            kind: u32, next: *const c_void, flags: u32, size: u64, usage: u32, sharing: u32,
            families: u32, family_list: *const u32,
        }
        MemoryRequirements { size: u64, alignment: u64, types: u32 }
        MemoryAllocateFlagsInfo { kind: u32, next: *const c_void, flags: u32, devices: u32 }
        BufferDeviceAddressInfo { kind: u32, next: *const c_void, buffer: Handle }
        BufferDeviceAddressFeatures {
            kind: u32, next: *const c_void, address: u32, replay: u32, devices: u32,
        }
        Maintenance3Properties {
            kind: u32, next: *const c_void, set_descriptors: u32, allocation: u64,
        }
        Maintenance4Properties { kind: u32, next: *const c_void, buffer: u64 }
        MemoryAllocateInfo { kind: u32, next: *const c_void, size: u64, memory_type: u32 }
        ShaderModuleCreateInfo {
            kind: u32, next: *const c_void, flags: u32, bytes: usize, code: *const u32,
        }
        SetLayoutBinding {
            binding: u32, descriptor: u32, count: u32, stages: u32, samplers: *const c_void,
        }
        SetLayoutCreateInfo {
            kind: u32, next: *const c_void, flags: u32, count: u32,
            bindings: *const SetLayoutBinding,
        }
        PipelineLayoutCreateInfo {
            kind: u32, next: *const c_void, flags: u32, sets: u32, set_layouts: *const Handle,
            ranges: u32, push_ranges: *const PushConstantRange,
        }
        PushConstantRange { stages: u32, offset: u32, size: u32 }
        StageCreateInfo {
            kind: u32, next: *const c_void, flags: u32, stage: u32, module: Handle,
            name: *const c_char, specialization: *const c_void,
        }
        ComputePipelineCreateInfo {
            kind: u32, next: *const c_void, flags: u32, stage: StageCreateInfo, layout: Handle,
            base: Handle, base_index: i32,
        }
        PoolSize { descriptor: u32, count: u32 }
        DescriptorPoolCreateInfo {
            kind: u32, next: *const c_void, flags: u32, max_sets: u32, count: u32,
            sizes: *const PoolSize,
        }
        DescriptorSetAllocateInfo {
            kind: u32, next: *const c_void, pool: Handle, count: u32, layouts: *const Handle,
        }
        DescriptorBufferInfo { buffer: Handle, offset: u64, range: u64 }
        WriteDescriptorSet {
            kind: u32, next: *const c_void, set: Handle, binding: u32, element: u32, count: u32,
            descriptor: u32, images: *const c_void, buffers: *const DescriptorBufferInfo,
            texels: *const c_void,
        }
        CommandPoolCreateInfo { kind: u32, next: *const c_void, flags: u32, family: u32 }
        CommandBufferAllocateInfo {
            kind: u32, next: *const c_void, pool: Handle, level: u32, count: u32,
        }
        CommandBufferBeginInfo {
            kind: u32, next: *const c_void, flags: u32, inheritance: *const c_void,
        }
        MemoryBarrier { kind: u32, next: *const c_void, from: u32, to: u32 }
        BufferCopy { from: u64, to: u64, size: u64 }
        SubmitInfo {
            kind: u32, next: *const c_void, waits: u32, wait_semaphores: *const Handle,
            wait_stages: *const u32, count: u32, commands: *const *mut c_void,
            signals: u32, signal_semaphores: *const Handle,
        }
        FenceCreateInfo { kind: u32, next: *const c_void, flags: u32 }
        QueryPoolCreateInfo {
            kind: u32, next: *const c_void, flags: u32, query: u32, count: u32, statistics: u32,
        }
    }
}

type Object = *mut c_void;
type Create<I> = unsafe extern "system" fn(Object, *const I, *const c_void, *mut Handle) -> Code;
type Destroy = unsafe extern "system" fn(Object, Handle, *const c_void);
type Lookup = unsafe extern "system" fn(Object, *const c_char) -> *mut c_void;

/// Declares a struct of functions of Vulkan and how to find them.
macro_rules! calls {
    ($name:ident { $($field:ident = $symbol:literal: $ty:ty),* $(,)? }) => {
        #[derive(Copy, Clone)]
        struct $name { $($field: $ty),* }

        impl $name {
            /// # Safety
            ///
            /// `find` finds functions of Vulkan for `of`, which is alive.
            unsafe fn new(find: Lookup, of: Object) -> Result<$name, String> {
                // SAFETY: the types are those that vulkan_core.h declares for
                // these names.
                unsafe {
                    Ok($name { $($field: {
                        let f = find(of, $symbol.as_ptr());
                        if f.is_null() {
                            return Err(format!(
                                "the Vulkan driver has no {}", $symbol.to_string_lossy()
                            ));
                        }
                        std::mem::transmute::<*mut c_void, $ty>(f)
                    }),* })
                }
            }
        }
    };
}

calls!(OfInstance {
    devices = c"vkEnumeratePhysicalDevices":
        unsafe extern "system" fn(Object, *mut u32, *mut Object) -> Code,
    properties = c"vkGetPhysicalDeviceProperties":
        unsafe extern "system" fn(Object, *mut Properties),
    more_properties = c"vkGetPhysicalDeviceProperties2":
        unsafe extern "system" fn(Object, *mut Properties2),
    memory = c"vkGetPhysicalDeviceMemoryProperties":
        unsafe extern "system" fn(Object, *mut vk::MemoryProperties),
    families = c"vkGetPhysicalDeviceQueueFamilyProperties":
        unsafe extern "system" fn(Object, *mut u32, *mut vk::QueueFamily),
    create_device = c"vkCreateDevice": unsafe extern "system" fn(
        Object, *const vk::DeviceCreateInfo, *const c_void, *mut Object) -> Code,
    of_device = c"vkGetDeviceProcAddr": Lookup,
});

calls!(OfDevice {
    queue = c"vkGetDeviceQueue": unsafe extern "system" fn(Object, u32, u32, *mut Object),
    create_buffer = c"vkCreateBuffer": Create<vk::BufferCreateInfo>,
    destroy_buffer = c"vkDestroyBuffer": Destroy,
    requirements = c"vkGetBufferMemoryRequirements":
        unsafe extern "system" fn(Object, Handle, *mut vk::MemoryRequirements),
    allocate = c"vkAllocateMemory": Create<vk::MemoryAllocateInfo>,
    free = c"vkFreeMemory": Destroy,
    bind_memory = c"vkBindBufferMemory":
        unsafe extern "system" fn(Object, Handle, Handle, u64) -> Code,
    map = c"vkMapMemory":
        unsafe extern "system" fn(Object, Handle, u64, u64, u32, *mut *mut c_void) -> Code,
    address = c"vkGetBufferDeviceAddress":
        unsafe extern "system" fn(Object, *const vk::BufferDeviceAddressInfo) -> u64,
    create_module = c"vkCreateShaderModule": Create<vk::ShaderModuleCreateInfo>,
    destroy_module = c"vkDestroyShaderModule": Destroy,
    create_set_layout = c"vkCreateDescriptorSetLayout": Create<vk::SetLayoutCreateInfo>,
    create_layout = c"vkCreatePipelineLayout": Create<vk::PipelineLayoutCreateInfo>,
    create_pipelines = c"vkCreateComputePipelines": unsafe extern "system" fn(
        Object, Handle, u32, *const vk::ComputePipelineCreateInfo, *const c_void,
        *mut Handle) -> Code,
    destroy_pipeline = c"vkDestroyPipeline": Destroy,
    create_sets = c"vkCreateDescriptorPool": Create<vk::DescriptorPoolCreateInfo>,
    allocate_sets = c"vkAllocateDescriptorSets": unsafe extern "system" fn(
        Object, *const vk::DescriptorSetAllocateInfo, *mut Handle) -> Code,
    update_sets = c"vkUpdateDescriptorSets": unsafe extern "system" fn(
        Object, u32, *const vk::WriteDescriptorSet, u32, *const c_void),
    create_commands = c"vkCreateCommandPool": Create<vk::CommandPoolCreateInfo>,
    allocate_commands = c"vkAllocateCommandBuffers": unsafe extern "system" fn(
        Object, *const vk::CommandBufferAllocateInfo, *mut Object) -> Code,
    free_commands = c"vkFreeCommandBuffers":
        unsafe extern "system" fn(Object, Handle, u32, *const Object),
    begin = c"vkBeginCommandBuffer":
        unsafe extern "system" fn(Object, *const vk::CommandBufferBeginInfo) -> Code,
    end = c"vkEndCommandBuffer": unsafe extern "system" fn(Object) -> Code,
    bind_pipeline = c"vkCmdBindPipeline": unsafe extern "system" fn(Object, u32, Handle),
    bind_sets = c"vkCmdBindDescriptorSets": unsafe extern "system" fn(
        Object, u32, Handle, u32, u32, *const Handle, u32, *const u32),
    push = c"vkCmdPushConstants":
        unsafe extern "system" fn(Object, Handle, u32, u32, u32, *const c_void),
    dispatch = c"vkCmdDispatchBase":
        unsafe extern "system" fn(Object, u32, u32, u32, u32, u32, u32),
    copy = c"vkCmdCopyBuffer":
        unsafe extern "system" fn(Object, Handle, Handle, u32, *const vk::BufferCopy),
    fill = c"vkCmdFillBuffer": unsafe extern "system" fn(Object, Handle, u64, u64, u32),
    barrier = c"vkCmdPipelineBarrier": unsafe extern "system" fn(
        Object, u32, u32, u32, u32, *const vk::MemoryBarrier, u32, *const c_void, u32,
        *const c_void),
    submit = c"vkQueueSubmit":
        unsafe extern "system" fn(Object, u32, *const vk::SubmitInfo, Handle) -> Code,
    create_fence = c"vkCreateFence": Create<vk::FenceCreateInfo>,
    wait = c"vkWaitForFences":
        unsafe extern "system" fn(Object, u32, *const Handle, u32, u64) -> Code,
    reset = c"vkResetFences": unsafe extern "system" fn(Object, u32, *const Handle) -> Code,
    idle = c"vkDeviceWaitIdle": unsafe extern "system" fn(Object) -> Code,
    create_stamps = c"vkCreateQueryPool": Create<vk::QueryPoolCreateInfo>,
    destroy_stamps = c"vkDestroyQueryPool": Destroy,
    reset_stamps = c"vkCmdResetQueryPool":
        unsafe extern "system" fn(Object, Handle, u32, u32),
    stamp = c"vkCmdWriteTimestamp": unsafe extern "system" fn(Object, u32, Handle, u32),
    stamps = c"vkGetQueryPoolResults": unsafe extern "system" fn(
        Object, Handle, u32, u32, usize, *mut u64, u64, u32) -> Code,
});

/// `VkPhysicalDeviceProperties` with the limits that frugl needs.
#[repr(C, align(8))]
struct Properties([u32; 206]);

#[repr(C)]
struct Properties2 {
    kind: u32,
    next: *mut c_void,
    properties: Properties,
}

/// `VkPhysicalDeviceDriverProperties`.
#[repr(C)]
struct Driver {
    kind: u32,
    next: *const c_void,
    id: u32,
    name: [u8; 256],
    info: [u8; 256],
    conformance: [u8; 4],
}

impl Driver {
    /// Its name and its version, as `radv, Mesa 25.2.8`.
    fn describe(&self) -> String {
        let text = |bytes: &[u8]| {
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            String::from_utf8_lossy(&bytes[..end]).into_owned()
        };
        format!("{}, {}", text(&self.name), text(&self.info))
    }
}

impl Properties {
    fn api(&self) -> u32 {
        self.0[0]
    }

    /// 1 for a chip in the processor, 2 for a card, 3 for one of a virtual
    /// machine and 4 for a processor.
    fn kind(&self) -> u32 {
        self.0[4]
    }

    fn name(&self) -> String {
        let bytes = self.0[5..69].iter().flat_map(|w| w.to_ne_bytes());
        let name: Vec<u8> = bytes.take_while(|&b| b != 0).collect();
        String::from_utf8_lossy(&name).into_owned()
    }

    /// The number at byte `at` of the limits.
    fn limit(&self, at: usize) -> u32 {
        self.0[(296 + at) / 4]
    }
}

const COMPUTE: u32 = 0x20;
const TRANSFER: u32 = 0x1000;
/// The compute stage and the stage of copies.
const COMPUTE_STAGE: u32 = 0x800;
const TRANSFER_STAGE: u32 = 0x1000;
const HOST_STAGE: u32 = 0x4000;
const HOST_READ: u32 = 0x2000;
/// The use of a buffer by its address.
const ADDRESSED: u32 = 0x20000;

/// The graphics card.
pub struct Card {
    pub name: String,
    /// The name and the version of its driver.
    pub driver: String,
    device: Object,
    f: OfDevice,
    /// The most bytes of an arena.
    pub range: u64,
    /// The bytes of each of its buffers but the last, a power of two.
    block: u64,
    /// The bytes of its largest heap of memory. It is one of its own if it is
    /// not part of the processor.
    pub memory: u64,
    types: vk::MemoryProperties,
    /// Whether it is part of the processor and shares the computer's memory.
    integrated: bool,
    /// Whether it is no card but a driver that computes on the processor.
    pub processor: bool,
    /// The most workgroups of a kernel along one axis.
    groups: u32,
    /// To what the start of a table in the shared buffer rounds up.
    align: usize,
    /// The nanoseconds of a tick of its clock.
    tick: f32,
    layout: Handle,
    /// The table of a kernel, at an offset that its dispatch gives.
    set: Handle,
    /// The buffer of [`SHARED`] bytes and where the host sees it.
    shared: Handle,
    host: *mut u8,
    /// The parts of [`TABLES`] that programs have.
    tables: Mutex<Vec<(usize, usize)>>,
    queue: Mutex<Queue>,
}

// SAFETY: any thread may call the functions of a device. What needs one caller
// at a time, the queue, the command pool and the shared buffer after the
// tables, is used only with `queue` locked.
unsafe impl Send for Card {}
// SAFETY: as above.
unsafe impl Sync for Card {}

struct Queue {
    queue: Object,
    commands: Handle,
    /// Records copies.
    copies: Object,
    fence: Handle,
    /// Set once a call has failed that leaves the card in no known state.
    lost: bool,
}

const NO_CARD: &str =
    "Vulkan finds no graphics card. Install the newest driver of AMD, Intel or NVIDIA";

const TOO_OLD: &str = "the driver of the graphics card is too old for frugl: install its newest \
                       driver or leave out --backend vulkan to run on the processor";

fn check(what: &str, code: Code) -> Result<(), String> {
    match code {
        0 => Ok(()),
        -1 | -2 => Err(format!(
            "the graphics card has no room for the {what}. Close other programs that use it or \
             take a smaller `budget` or --context"
        )),
        -4 => Err(format!(
            "the graphics card stopped during the {what}. If the system log says that it was \
             reset, update its driver"
        )),
        // No driver of Vulkan 1.2, or one without bufferDeviceAddress.
        -9 => Err(NO_CARD.into()),
        -8 => Err(TOO_OLD.into()),
        e => Err(format!("Vulkan failed at the {what} (error {e})")),
    }
}

/// The card that steps run on, opened once.
pub(crate) fn card() -> Result<&'static Card, String> {
    static CARD: OnceLock<Result<Card, String>> = OnceLock::new();
    CARD.get_or_init(Card::open).as_ref().map_err(String::clone)
}

impl Card {
    fn open() -> Result<Card, String> {
        let name = if cfg!(windows) {
            "vulkan-1.dll"
        } else if cfg!(target_os = "macos") {
            return Err("a Mac runs steps with --backend metal".into());
        } else {
            "libvulkan.so.1"
        };
        // SAFETY: this is the loader of Vulkan. It stays open.
        let lib = unsafe { sys::open(Path::new(name)) }.map_err(|e| {
            format!(
                "this needs the Vulkan driver of your graphics card: {e}. {}",
                match cfg!(windows) {
                    true => "Install the newest driver of AMD, Intel or NVIDIA",
                    false => "On Ubuntu run `sudo apt install mesa-vulkan-drivers libvulkan1`",
                }
            )
        })?;
        // SAFETY: the types are those that vulkan_core.h declares. Each call
        // gets pointers to live locals, and what they point to lives as long.
        unsafe {
            let find = sys::symbol(lib, c"vkGetInstanceProcAddr")?;
            let find: Lookup = std::mem::transmute(find);
            let create = find(null_mut(), c"vkCreateInstance".as_ptr());
            if create.is_null() {
                return Err("the Vulkan loader has no vkCreateInstance".into());
            }
            let create: unsafe extern "system" fn(
                *const vk::InstanceCreateInfo,
                *const c_void,
                *mut Object,
            ) -> Code = std::mem::transmute(create);
            let app = vk::ApplicationInfo {
                kind: 0,
                next: null(),
                name: c"frugl".as_ptr(),
                version: 0,
                engine: null(),
                engine_version: 0,
                api: 1 << 22 | 2 << 12,
            };
            let info = vk::InstanceCreateInfo {
                kind: 1,
                next: null(),
                flags: 0,
                app: &app,
                layers: 0,
                layer_names: null(),
                extensions: 0,
                extension_names: null(),
            };
            let mut instance = null_mut();
            check("start of Vulkan", create(&info, null(), &mut instance))?;
            let i = OfInstance::new(find, instance)?;
            let mut n = 0;
            check(
                "search for cards",
                (i.devices)(instance, &mut n, null_mut()),
            )?;
            let mut all = vec![null_mut(); n as usize];
            check(
                "search for cards",
                (i.devices)(instance, &mut n, all.as_mut_ptr()),
            )?;
            let cards = all.into_iter().map(|d| {
                let mut p = Properties([0; 206]);
                (i.properties)(d, &mut p);
                (d, p)
            });
            let mut cards: Vec<_> = cards
                .filter(|(_, p)| p.api() >= 1 << 22 | 2 << 12)
                .collect();
            // The fastest kind first, and of two the first that Vulkan gives.
            // Windows can show a card a second time, through Direct3D.
            cards.sort_by_key(|(_, p)| match p.kind() {
                1..4 if p.name().starts_with("Microsoft Direct3D12") => 3,
                2 => 0,
                1 => 1,
                3 => 2,
                _ => 4,
            });
            // An old card may start without what frugl needs.
            let mut why = Err(if n == 0 { NO_CARD } else { TOO_OLD }.to_string());
            for (k, (physical, p)) in cards.iter().enumerate() {
                match Card::start(&i, *physical, p) {
                    Err(e) if k == 0 => why = Err(e),
                    Err(_) => {}
                    card => return card,
                }
            }
            why
        }
    }

    /// # Safety
    ///
    /// `physical` is a device of the instance that `i` is of, and `p` its
    /// properties.
    unsafe fn start(i: &OfInstance, physical: Object, p: &Properties) -> Result<Card, String> {
        // SAFETY: as in `open`.
        unsafe {
            let mut n = 0;
            (i.families)(physical, &mut n, null_mut());
            let none = vk::QueueFamily {
                flags: 0,
                count: 0,
                timestamp_bits: 0,
                granularity: [0; 3],
            };
            let mut families = vec![none; n as usize];
            (i.families)(physical, &mut n, families.as_mut_ptr());
            // One that does not draw the screen leaves it free, so it comes
            // first. Bit 0 is graphics and bit 1 compute.
            let family = (0..families.len())
                .filter(|&k| families[k].flags & 2 != 0)
                .min_by_key(|&k| families[k].flags & 1)
                .ok_or("the graphics card has no queue for compute")?
                as u32;
            let priority = 1.0;
            let queue_info = vk::QueueCreateInfo {
                kind: 2,
                next: null(),
                flags: 0,
                family,
                count: 1,
                priorities: &priority,
            };
            let features = vk::BufferDeviceAddressFeatures {
                kind: 1000257000,
                next: null(),
                address: 1,
                replay: 0,
                devices: 0,
            };
            let info = vk::DeviceCreateInfo {
                kind: 3,
                next: (&raw const features).cast(),
                flags: 0,
                queues: 1,
                queue_infos: &queue_info,
                layers: 0,
                layer_names: null(),
                extensions: 0,
                extension_names: null(),
                features: null(),
            };
            let mut device = null_mut();
            check(
                "start of the card",
                (i.create_device)(physical, &info, null(), &mut device),
            )?;
            let f = OfDevice::new(i.of_device, device)?;
            let mut types = vk::MemoryProperties {
                types: 0,
                all_types: [vk::MemoryType { flags: 0, heap: 0 }; 32],
                heaps: 0,
                all_heaps: [vk::MemoryHeap { size: 0, flags: 0 }; 16],
            };
            (i.memory)(physical, &mut types);
            // A driver older than Vulkan 1.3 does not know this one.
            let mut largest = vk::Maintenance4Properties {
                kind: 1000413001,
                next: null(),
                buffer: u64::MAX,
            };
            let mut driver = Driver {
                kind: 1000196000,
                next: match p.api() >= 1 << 22 | 3 << 12 {
                    true => (&raw mut largest).cast(),
                    false => null(),
                },
                id: 0,
                name: [0; 256],
                info: [0; 256],
                conformance: [0; 4],
            };
            let mut limits = vk::Maintenance3Properties {
                kind: 1000168000,
                next: (&raw mut driver).cast(),
                set_descriptors: 0,
                allocation: 0,
            };
            let mut all = Properties2 {
                kind: 1000059001,
                next: (&raw mut limits).cast(),
                properties: Properties([0; 206]),
            };
            (i.more_properties)(physical, &mut all);
            let block = limits.allocation.min(largest.buffer).min(MOST_AT_ONCE);
            let block = 1 << block.max(1).ilog2();
            // The table of a kernel and that of the arena.
            let bindings = [0, 1].map(|binding| vk::SetLayoutBinding {
                binding,
                descriptor: 8,
                count: 1,
                stages: COMPUTE,
                samplers: null(),
            });
            let info = vk::SetLayoutCreateInfo {
                kind: 32,
                next: null(),
                flags: 0,
                count: 2,
                bindings: bindings.as_ptr(),
            };
            let what = "start of the card";
            let mut set_layout = 0;
            check(
                what,
                (f.create_set_layout)(device, &info, null(), &mut set_layout),
            )?;
            // The address of the arena.
            let address = vk::PushConstantRange {
                stages: COMPUTE,
                offset: 0,
                size: 8,
            };
            let info = vk::PipelineLayoutCreateInfo {
                kind: 30,
                next: null(),
                flags: 0,
                sets: 1,
                set_layouts: &set_layout,
                ranges: 1,
                push_ranges: &address,
            };
            let mut layout = 0;
            check(what, (f.create_layout)(device, &info, null(), &mut layout))?;
            let mut queue = null_mut();
            (f.queue)(device, family, 0, &mut queue);
            // Its command buffers can be recorded again.
            let info = vk::CommandPoolCreateInfo {
                kind: 39,
                next: null(),
                flags: 2,
                family,
            };
            let mut commands = 0;
            check(
                what,
                (f.create_commands)(device, &info, null(), &mut commands),
            )?;
            let info = vk::FenceCreateInfo {
                kind: 8,
                next: null(),
                flags: 0,
            };
            let mut fence = 0;
            check(what, (f.create_fence)(device, &info, null(), &mut fence))?;
            let heaps = &types.all_heaps[..types.heaps as usize];
            let integrated = p.kind() == 1;
            let own = (heaps.iter().filter(|h| integrated || h.flags & 1 != 0)).map(|h| h.size);
            let mut card = Card {
                name: p.name(),
                driver: driver.describe(),
                device,
                f,
                // A kernel counts words with 31 bits.
                range: (block * BLOCKS as u64).min(1 << 33),
                block,
                memory: own.max().unwrap_or(0),
                types,
                integrated,
                processor: p.kind() == 4,
                groups: (p.limit(220).min(p.limit(224))).min(65535),
                align: (p.limit(320) as usize).max(16),
                tick: f32::from_bits(p.limit(424)),
                layout,
                set: 0,
                shared: 0,
                host: null_mut(),
                tables: Mutex::new(Vec::new()),
                queue: Mutex::new(Queue {
                    queue,
                    commands,
                    copies: null_mut(),
                    fence,
                    lost: false,
                }),
            };
            // Visible to the host and coherent, and cached if there is such
            // memory, since the host also reads it.
            let (shared, memory) = card.buffer(SHARED as u64, 0x13, &[0xe, 0x6], what)?;
            let mut host = null_mut();
            check(
                what,
                (f.map)(device, memory, 0, SHARED as u64, 0, &mut host),
            )?;
            (card.shared, card.host) = (shared, host.cast());
            card.set = card.tables_set(set_layout)?;
            let copies = card.record(&card.lock(), 1)?[0];
            card.lock().copies = copies;
            Ok(card)
        }
    }

    /// Fails if the card has no room for an arena of `bytes`.
    fn fits(&self, bytes: u64) -> Result<(), String> {
        let fmt = frugl_plan::fmt_bytes;
        if bytes > self.range {
            return Err(format!(
                "the program takes {} and --backend vulkan runs at most {}: take a smaller \
                 `budget` or --context",
                fmt(bytes),
                fmt(self.range)
            ));
        }
        // Windows may give more than the card has, and moves it back and forth.
        if !self.integrated && bytes > self.memory {
            return Err(format!(
                "the program takes {} and {} has {}: take a smaller `budget` or --context",
                fmt(bytes),
                self.name,
                fmt(self.memory)
            ));
        }
        Ok(())
    }

    /// The kernels of `p`, or why the card cannot run them.
    fn emit(&self, p: &KernelProgram, layout: &Layout) -> Result<Wgsl, String> {
        // A kernel counts the elements of a tensor with 31 bits. The words of
        // the others are few enough in an arena of `card.range` bytes.
        let long = |b: &&frugl_sched::Buffer| b.elems > i32::MAX as usize && b.dtype.bytes(4) < 16;
        if let Some(b) = p.buffers.iter().find(long) {
            return Err(format!(
                "`{}` has {} values and --backend vulkan reads at most {} of one tensor: write it \
                 as two params",
                b.name,
                b.elems,
                i32::MAX
            ));
        }
        let gpu = frugl_codegen_wgsl::emit(p, layout);
        // The driver compiles for a minute, so what cannot run ends here.
        self.fits(gpu.bytes)?;
        let long = gpu.kernels.iter().position(|d| d.turns > MOST_TURNS);
        if let Some(k) = long.filter(|_| !self.processor) {
            return Err(too_long(&describe(p, layout)[k], gpu.kernels[k].turns));
        }
        Ok(gpu)
    }

    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A buffer of `bytes` for `usage` and its memory, of the first of `kinds`
    /// that the card has room in. A failure names `what` it is for.
    fn buffer(
        &self,
        bytes: u64,
        usage: u32,
        kinds: &[u32],
        what: &str,
    ) -> Result<(Handle, Handle), String> {
        let (f, device) = (&self.f, self.device);
        let info = vk::BufferCreateInfo {
            kind: 12,
            next: null(),
            flags: 0,
            size: bytes,
            usage,
            sharing: 0,
            families: 0,
            family_list: null(),
        };
        // SAFETY: the device is alive, the pointers are to live locals, and
        // what a failure leaves unused is freed once.
        unsafe {
            let mut buffer = 0;
            check(what, (f.create_buffer)(device, &info, null(), &mut buffer))?;
            let mut need = vk::MemoryRequirements {
                size: 0,
                alignment: 0,
                types: 0,
            };
            (f.requirements)(device, buffer, &mut need);
            let types = &self.types.all_types[..self.types.types as usize];
            let of = |kind: &u32| {
                let kind = *kind;
                // 0xc0 is memory of AMD's that a device has to ask for.
                (0..types.len()).filter(move |&k| {
                    let flags = types[k].flags;
                    need.types & 1 << k != 0 && flags & kind == kind && flags & 0xc0 == 0
                })
            };
            // Kernels reach it by its address.
            let flags = vk::MemoryAllocateFlagsInfo {
                kind: 1000060000,
                next: null(),
                flags: 2,
                devices: 0,
            };
            let mut memory = 0;
            let mut got = Err("the graphics card has no memory for a buffer".into());
            for k in kinds.iter().flat_map(of) {
                let info = vk::MemoryAllocateInfo {
                    kind: 5,
                    next: match usage & ADDRESSED != 0 {
                        true => (&raw const flags).cast(),
                        false => null(),
                    },
                    size: need.size,
                    memory_type: k as u32,
                };
                got = check(what, (f.allocate)(device, &info, null(), &mut memory));
                if got.is_ok() {
                    got = check(what, (f.bind_memory)(device, buffer, memory, 0));
                    break;
                }
            }
            if let Err(e) = got {
                (f.destroy_buffer)(device, buffer, null());
                (f.free)(device, memory, null());
                return Err(e);
            }
            Ok((buffer, memory))
        }
    }

    /// `n` new command buffers.
    fn record(&self, q: &Queue, n: usize) -> Result<Vec<Object>, String> {
        let info = vk::CommandBufferAllocateInfo {
            kind: 40,
            next: null(),
            pool: q.commands,
            level: 0,
            count: n as u32,
        };
        let mut all = vec![null_mut(); n];
        // SAFETY: the caller holds the queue, and `all` has room for them.
        let code = unsafe { (self.f.allocate_commands)(self.device, &info, all.as_mut_ptr()) };
        check("commands", code).map(|()| all)
    }

    /// Records `f` into the command buffer `c`, which runs once if `once`.
    fn recorded(&self, c: Object, once: bool, f: impl FnOnce()) -> Result<(), String> {
        let info = vk::CommandBufferBeginInfo {
            kind: 42,
            next: null(),
            flags: u32::from(once),
            inheritance: null(),
        };
        // SAFETY: the callers hold the queue, whose pool `c` is of, and `c`
        // does not run.
        unsafe {
            check("commands", (self.f.begin)(c, &info))?;
            f();
            check("commands", (self.f.end)(c))
        }
    }

    /// Lets what `stages` do next see all that `after` have stored.
    fn barrier(&self, c: Object, after: u32, stages: u32) {
        let access = |stages: u32| {
            [
                (COMPUTE_STAGE, 0x60),
                (TRANSFER_STAGE, 0x800 | TRANSFER),
                (HOST_STAGE, HOST_READ),
            ]
            .iter()
            .filter(|(s, _)| stages & s != 0)
            .fold(0, |all, (_, a)| all | a)
        };
        let b = vk::MemoryBarrier {
            kind: 46,
            next: null(),
            from: access(after),
            to: access(stages),
        };
        // SAFETY: the callers record `c`.
        unsafe { (self.f.barrier)(c, after, stages, 0, 1, &b, 0, null(), 0, null()) };
    }

    /// Runs command buffers in order, each a submission of its own, and waits
    /// for the last one.
    fn run(&self, q: &mut Queue, commands: &[Object]) -> Result<(), String> {
        if q.lost {
            return Err("the graphics card stopped earlier in this run".into());
        }
        let go = || {
            for (k, c) in commands.iter().enumerate() {
                let info = vk::SubmitInfo {
                    kind: 4,
                    next: null(),
                    waits: 0,
                    wait_semaphores: null(),
                    wait_stages: null(),
                    count: 1,
                    commands: c,
                    signals: 0,
                    signal_semaphores: null(),
                };
                let fence = if k + 1 == commands.len() { q.fence } else { 0 };
                // SAFETY: the queue is locked and the commands are recorded.
                check("step", unsafe { (self.f.submit)(q.queue, 1, &info, fence) })?;
            }
            // SAFETY: the fence is the queue's, which the last one signals.
            unsafe {
                let wait = (self.f.wait)(self.device, 1, &q.fence, 1, u64::MAX);
                check("step", wait)?;
                check("step", (self.f.reset)(self.device, 1, &q.fence))
            }
        };
        let done = go();
        if done.is_err() {
            q.lost = true;
            // What was submitted before may still use the arena.
            // SAFETY: the queue is locked.
            unsafe { (self.f.idle)(self.device) };
        }
        done
    }
}

/// The copy of an arena on the card, in as many buffers as it takes. Kernels
/// of a program that fits in the first one get its address. Those of a larger
/// one find all addresses in a table and see at each access which they need.
pub(crate) struct Memory {
    card: &'static Card,
    pub bytes: u64,
    /// The buffers and their memory. Each but the last has `block` bytes.
    blocks: Vec<(Handle, Handle)>,
    block: u64,
    /// Where kernels find the first one.
    address: u64,
    /// Where the table of all of them starts in the shared buffer and its bytes.
    table: (usize, usize),
}

impl Memory {
    pub fn new(bytes: usize) -> Result<Memory, String> {
        Memory::in_blocks(bytes, card()?.block)
    }

    fn in_blocks(bytes: usize, block: u64) -> Result<Memory, String> {
        let card = card()?;
        let bytes = (bytes as u64).next_multiple_of(16);
        card.fits(bytes)?;
        let mut m = Memory {
            card,
            bytes,
            blocks: Vec::new(),
            block,
            address: 0,
            table: card.take_table((BLOCKS * 16).next_multiple_of(card.align))?,
        };
        // The memory of its own that a chip has may be small.
        let kinds: &[u32] = if card.integrated { &[1, 0] } else { &[1] };
        for start in (0..bytes).step_by(block as usize) {
            let size = block.min(bytes - start);
            let what = format!("{} of memory", frugl_plan::fmt_bytes(bytes));
            let (buffer, memory) = card.buffer(size, ADDRESSED | 0x3, kinds, &what)?;
            let info = vk::BufferDeviceAddressInfo {
                kind: 1000244001,
                next: null(),
                buffer,
            };
            // SAFETY: the buffer is alive and was made to be used so. The table
            // is this arena's and has room for `BLOCKS` addresses, and no
            // kernel reads it yet.
            unsafe {
                let address = (card.f.address)(card.device, &info);
                let to = card.host.add(m.table.0 + m.blocks.len() * 16);
                to.cast::<u64>().write(address);
                if start == 0 {
                    m.address = address;
                }
            }
            m.blocks.push((buffer, memory));
        }
        // The arena of a step starts as zeros.
        let mut q = card.lock();
        let c = q.copies;
        card.recorded(c, true, || {
            for (start, &(buffer, _)) in (0..bytes).step_by(block as usize).zip(&m.blocks) {
                let size = block.min(bytes - start);
                // SAFETY: `c` is being recorded and the buffer is alive.
                unsafe { (card.f.fill)(c, buffer, 0, size, 0) };
            }
            card.barrier(c, TRANSFER_STAGE, COMPUTE_STAGE | TRANSFER_STAGE);
        })?;
        card.run(&mut q, &[c])?;
        drop(q);
        Ok(m)
    }

    /// Copies `from` to byte `at` of the arena.
    pub fn upload(&self, at: u64, from: &[u8]) -> Result<(), String> {
        let mut q = self.card.lock();
        let mut start = 0;
        for part in from.chunks(ROOM) {
            self.card
                .shared_mut(&mut q, TABLES, part.len())
                .copy_from_slice(part);
            let copy = [region(TABLES as u64, at + start, part.len())];
            self.copies(&mut q, &copy, true)?;
            start += part.len() as u64;
        }
        Ok(())
    }

    /// Copies the bytes at `at` of the arena to `to`.
    pub fn download(&self, at: u64, to: &mut [u8]) -> Result<(), String> {
        let mut q = self.card.lock();
        let mut start = 0;
        for part in to.chunks_mut(ROOM) {
            let copy = [region(at + start, TABLES as u64, part.len())];
            self.copies(&mut q, &copy, false)?;
            part.copy_from_slice(self.card.shared_mut(&mut q, TABLES, part.len()));
            start += part.len() as u64;
        }
        Ok(())
    }

    /// Copies `bytes` within the arena, from byte `from` to byte `to`, which
    /// do not overlap.
    pub fn copy_within(&self, from: u64, to: u64, bytes: usize) -> Result<(), String> {
        let card = self.card;
        let mut q = card.lock();
        let c = q.copies;
        card.recorded(c, true, || {
            let mut done = 0;
            while done < bytes as u64 {
                let [(a, i), (b, j)] =
                    [from, to].map(|at| ((at + done) / self.block, (at + done) % self.block));
                let n = (bytes as u64 - done).min(self.block - i.max(j));
                let part = region(i, j, n as usize);
                let [a, b] = [a, b].map(|k| self.blocks[k as usize].0);
                // SAFETY: `c` is being recorded and both parts lie in the
                // buffers.
                unsafe { (card.f.copy)(c, a, b, 1, &part) };
                done += n;
            }
            card.barrier(c, TRANSFER_STAGE, COMPUTE_STAGE | TRANSFER_STAGE);
        })?;
        card.run(&mut q, &[c])
    }

    /// Records copies between the shared buffer and the arena, whose bytes they
    /// count from its start.
    fn record_copies(&self, c: Object, all: &[vk::BufferCopy], up: bool) {
        let card = self.card;
        let next = match up {
            true => COMPUTE_STAGE | TRANSFER_STAGE,
            false => HOST_STAGE,
        };
        for (&(buffer, _), start) in self.blocks.iter().zip((0..).step_by(self.block as usize)) {
            // The part of each copy that lies in this buffer.
            let part = |r: &vk::BufferCopy| {
                let (at, other) = if up { (r.to, r.from) } else { (r.from, r.to) };
                let first = at.max(start);
                let end = (at + r.size).min(start + self.block);
                let (here, there) = (first - start, other + (first - at));
                let (from, to) = if up { (there, here) } else { (here, there) };
                (first < end).then(|| region(from, to, (end - first) as usize))
            };
            let parts: Vec<_> = all.iter().filter_map(part).collect();
            if parts.is_empty() {
                continue;
            }
            let (from, to) = match up {
                true => (card.shared, buffer),
                false => (buffer, card.shared),
            };
            // SAFETY: the callers record `c`, and the parts lie in the buffers.
            unsafe { (card.f.copy)(c, from, to, parts.len() as u32, parts.as_ptr()) };
        }
        card.barrier(c, TRANSFER_STAGE, next);
    }

    fn copies(&self, q: &mut Queue, all: &[vk::BufferCopy], up: bool) -> Result<(), String> {
        let c = q.copies;
        (self.card).recorded(c, true, || self.record_copies(c, all, up))?;
        self.card.run(q, &[c])
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        let (f, device) = (&self.card.f, self.card.device);
        for &(buffer, memory) in &self.blocks {
            // SAFETY: every run waits for its end, so nothing uses these.
            unsafe {
                (f.destroy_buffer)(device, buffer, null());
                (f.free)(device, memory, null());
            }
        }
        self.card.free_table(self.table);
    }
}

/// The most groups of four starts that a kernel reads. Every card sees 16 KiB
/// of a table.
const MOST_SLOTS: usize = 1024;

/// Where the status and the loss of a step arrive in the shared buffer.
const RESULT: usize = SHARED - 16;

/// The bytes of the shared buffer for tensors on their way.
const ROOM: usize = RESULT - TABLES;

fn region(from: u64, to: u64, bytes: usize) -> vk::BufferCopy {
    vk::BufferCopy {
        from,
        to,
        size: bytes as u64,
    }
}

impl Card {
    /// The `n` bytes at `at` of the shared buffer, after the tables.
    fn shared_mut<'q>(&self, _: &'q mut Queue, at: usize, n: usize) -> &'q mut [u8] {
        assert!(at >= TABLES && at + n <= SHARED);
        // SAFETY: the bytes lie in the buffer. Only who holds the queue uses
        // them, and the card does not while the queue is free.
        unsafe { std::slice::from_raw_parts_mut(self.host.add(at), n) }
    }

    /// The set that shows a kernel its table and that of the arena.
    fn tables_set(&self, layout: Handle) -> Result<Handle, String> {
        let what = "start of the card";
        let (f, device) = (&self.f, self.device);
        let size = vk::PoolSize {
            descriptor: 8,
            count: 2,
        };
        let info = vk::DescriptorPoolCreateInfo {
            kind: 33,
            next: null(),
            flags: 0,
            max_sets: 1,
            count: 1,
            sizes: &size,
        };
        // SAFETY: the device is alive and the pointers are to live locals.
        unsafe {
            let (mut pool, mut set) = (0, 0);
            check(what, (f.create_sets)(device, &info, null(), &mut pool))?;
            let info = vk::DescriptorSetAllocateInfo {
                kind: 34,
                next: null(),
                pool,
                count: 1,
                layouts: &layout,
            };
            check(what, (f.allocate_sets)(device, &info, &mut set))?;
            for (binding, rows) in [(0, MOST_SLOTS), (1, BLOCKS)] {
                let table = vk::DescriptorBufferInfo {
                    buffer: self.shared,
                    offset: 0,
                    range: (rows * 16) as u64,
                };
                let write = vk::WriteDescriptorSet {
                    kind: 35,
                    next: null(),
                    set,
                    binding,
                    element: 0,
                    count: 1,
                    descriptor: 8,
                    images: null(),
                    buffers: &table,
                    texels: null(),
                };
                (f.update_sets)(device, 1, &write, 0, null());
            }
            Ok(set)
        }
    }

    /// Takes `n` bytes of the tables and gives where they start and `n`.
    fn take_table(&self, n: usize) -> Result<(usize, usize), String> {
        let mut taken = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
        let mut at = 0;
        for &(start, end) in taken.iter() {
            if at + n <= start {
                break;
            }
            at = end;
        }
        if at + n > TABLES {
            return Err(
                "the models of this run have more kernels than --backend vulkan starts: leave it \
                 out to run on the processor"
                    .into(),
            );
        }
        taken.push((at, at + n));
        taken.sort_unstable();
        Ok((at, n))
    }

    /// Gives back what [`Card::take_table`] gave.
    fn free_table(&self, (at, n): (usize, usize)) {
        let mut taken = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(i) = taken.iter().position(|t| *t == (at, at + n)) {
            taken.remove(i);
        }
    }
}

/// The programs of a trainer or a sampler, ready for the card.
pub(crate) struct Programs(Vec<(&'static str, Program)>);

pub(crate) struct Program {
    card: &'static Card,
    pipelines: Vec<Handle>,
    kernels: Vec<Dispatch>,
    /// Where its tables start in the shared buffer and the bytes of each.
    table: usize,
    each: usize,
    inputs: Vec<(u64, usize)>,
    scalars: Vec<u64>,
    pub persistent: Vec<u64>,
    pub outputs: Vec<u64>,
    loss: Option<u64>,
    /// The size of the arena that it needs.
    pub arena_bytes: usize,
}

impl Programs {
    /// The `models`, each a name, a program and its memory layout, whose
    /// kernels the driver compiles on `threads` threads.
    pub fn new(
        models: &[(&'static str, &KernelProgram, &Layout)],
        threads: usize,
    ) -> Result<Programs, String> {
        let card = card()?;
        // The driver compiles the first one only if the card can run them all.
        let all = (models.iter())
            .map(|&(name, p, layout)| Ok((name, p, card.emit(p, layout)?)))
            .collect::<Result<Vec<_>, String>>()?;
        (all.into_iter())
            .map(|(name, p, gpu)| Ok((name, Program::compile(p, gpu, threads, card.block)?)))
            .collect::<Result<_, _>>()
            .map(Programs)
    }

    pub fn get(&self, name: &str) -> Result<&Program, String> {
        (self.0.iter().find(|p| p.0 == name).map(|p| &p.1))
            .ok_or_else(|| format!("internal error: there is no program `{name}`"))
    }
}

/// Rows of workgroups of the kernel number `kernel`, each of `x` groups.
#[derive(Debug, PartialEq)]
struct Part {
    kernel: usize,
    x: usize,
    first: usize,
    rows: usize,
}

/// The kernels of each submission, of which one with much work has several, on a
/// card with at most `groups` workgroups along an axis.
fn parts(kernels: &[Dispatch], groups: usize) -> Vec<Vec<Part>> {
    let mut all = vec![Vec::new()];
    let (mut work, mut turns) = (0, 0);
    for (kernel, d) in kernels.iter().enumerate() {
        let n = d.workgroups.max(1);
        // A row has the groups of one submission, or more if the card
        // could not count the rows otherwise.
        let each = (d.work / n as u64).max(1);
        let most = usize::try_from(AT_ONCE / each).unwrap_or(usize::MAX).max(1);
        let x = most.max(n.div_ceil(groups)).min(groups).min(n);
        let y = n.div_ceil(x);
        let at_once = (most / x).max(1);
        for first in (0..y).step_by(at_once) {
            let rows = at_once.min(y - first);
            let more = each * (x * rows) as u64;
            if work > 0 && (work + more > AT_ONCE || turns + d.turns > TURNS_AT_ONCE) {
                all.push(Vec::new());
                (work, turns) = (0, 0);
            }
            work += more;
            turns += d.turns;
            let part = Part {
                kernel,
                x,
                first,
                rows,
            };
            all.last_mut().expect("it starts with one").push(part);
        }
    }
    all
}

/// The error of a kernel that the driver would stop.
fn too_long(what: &str, turns: u64) -> String {
    format!(
        "`{what}` is a loop of {turns} turns in a row and --backend vulkan runs at most \
         {MOST_TURNS}, since a driver resets a card that works on one for two seconds: take a \
         smaller --context or batch, or leave out --backend vulkan to run on the processor"
    )
}

impl Program {
    /// The program `p` for an arena in blocks of `block` bytes.
    fn new(
        p: &KernelProgram,
        layout: &Layout,
        threads: usize,
        block: u64,
    ) -> Result<Program, String> {
        let card = card()?;
        Program::compile(p, card.emit(p, layout)?, threads, block)
    }

    /// The same with the kernels `gpu` of `p`.
    fn compile(
        p: &KernelProgram,
        gpu: Wgsl,
        threads: usize,
        block: u64,
    ) -> Result<Program, String> {
        let card = card()?;
        let slots = gpu.kernels.iter().map(|k| k.at.len().div_ceil(4)).max();
        let slots = slots.unwrap_or(1).max(1);
        if slots > MOST_SLOTS {
            return Err("internal error: a kernel reads too many buffers".into());
        }
        let each = (slots * 16).next_multiple_of(card.align);
        let (table, _) = card.take_table(each * gpu.kernels.len())?;
        for (k, d) in gpu.kernels.iter().enumerate() {
            for (j, &at) in d.at.iter().enumerate() {
                // SAFETY: `take_table` gave these bytes to this program, and no
                // kernel reads them yet. A step sees all that the host wrote
                // before it was submitted.
                unsafe {
                    let to = card.host.add(table + k * each).cast::<u32>();
                    to.add(j).write(at as u32);
                }
            }
        }
        let at = |b: &frugl_sched::BufferId| gpu.addr[b.index()];
        let loss = p.outputs.iter().find(|(name, b)| {
            let b = p.buffer(*b);
            name == "loss" && b.dtype == DType::F32 && b.elems == 1
        });
        let mut program = Program {
            card,
            pipelines: vec![0; gpu.pipelines.len()],
            inputs: (p.inputs.iter())
                .map(|b| (at(b), p.buffer(*b).bytes() as usize))
                .collect(),
            scalars: p.scalars.iter().map(at).collect(),
            persistent: p.persistent.iter().map(at).collect(),
            outputs: p.outputs.iter().map(|(_, b)| at(b)).collect(),
            loss: loss.map(|(_, b)| at(b)),
            arena_bytes: gpu.bytes as usize,
            table,
            each,
            kernels: gpu.kernels,
        };
        let prelude = prelude(slots);
        let split = (gpu.bytes > block).then_some(block as u32);
        let next = AtomicUsize::new(0);
        let jobs = Mutex::new((&mut program.pipelines, Ok(())));
        let work = || {
            while let Some(text) = gpu.pipelines.get(next.fetch_add(1, Ordering::Relaxed)) {
                let made = card.pipeline(&spirv::compile(&format!("{prelude}{text}"), split));
                let i = (gpu.pipelines.iter()).position(|t| std::ptr::eq(t, text));
                let mut jobs = jobs.lock().unwrap();
                match made {
                    Ok(p) => jobs.0[i.unwrap()] = p,
                    Err(e) => jobs.1 = Err(e),
                }
            }
        };
        std::thread::scope(|s| {
            for _ in 1..threads.min(gpu.pipelines.len()) {
                s.spawn(work);
            }
            work();
        });
        jobs.into_inner().unwrap().1?;
        Ok(program)
    }

    /// Records its kernels to run on `memory`.
    pub fn on(&self, memory: &Memory) -> Result<Recorded, String> {
        self.record(memory, &parts(&self.kernels, self.card.groups as usize), 0)
    }

    /// Records `parts` to run on `memory`. The clock of the card writes its time
    /// to the pool `stamps`, if it is not 0, where each submission starts and
    /// after each part.
    fn record(
        &self,
        memory: &Memory,
        parts: &[Vec<Part>],
        stamps: Handle,
    ) -> Result<Recorded, String> {
        let card = self.card;
        let mut next = 0;
        // It drops after the queue, which it locks to free its commands.
        let mut r = Recorded {
            card,
            commands: Vec::new(),
        };
        let q = card.lock();
        r.commands = card.record(&q, parts.len())?;
        for (i, (&c, part)) in r.commands.iter().zip(parts).enumerate() {
            card.recorded(c, false, || {
                let mut stamp = || {
                    if stamps != 0 {
                        // SAFETY: `c` is being recorded and the pool has a
                        // place for each of these.
                        unsafe {
                            (card.f.reset_stamps)(c, stamps, next, 1);
                            (card.f.stamp)(c, COMPUTE_STAGE, stamps, next);
                        }
                        next += 1;
                    }
                };
                stamp();
                let address = (&raw const memory.address).cast();
                // SAFETY: `c` is being recorded, and this copies the address.
                unsafe { (card.f.push)(c, card.layout, COMPUTE, 0, 8, address) };
                for p in part {
                    let pipeline = self.pipelines[self.kernels[p.kernel].pipeline];
                    let table = self.table + p.kernel * self.each;
                    let tables = [table, memory.table.0].map(|at| at as u32);
                    let [x, first, rows] = [p.x, p.first, p.rows].map(|n| n as u32);
                    // SAFETY: `c` is being recorded. The pipeline, the layout
                    // and the set are of this card and outlive the commands.
                    unsafe {
                        (card.f.bind_pipeline)(c, 1, pipeline);
                        (card.f.bind_sets)(c, 1, card.layout, 0, 1, &card.set, 2, tables.as_ptr());
                        (card.f.dispatch)(c, 0, first, 0, x, rows, 1);
                    }
                    card.barrier(c, COMPUTE_STAGE, COMPUTE_STAGE | TRANSFER_STAGE);
                    stamp();
                }
                if i + 1 == parts.len() {
                    let result = RESULT as u64;
                    let status = region(0, result, 4);
                    let loss = region(self.loss.unwrap_or(0), result + 4, 4);
                    memory.record_copies(c, &[status, loss], false);
                }
            })?;
        }
        Ok(r)
    }

    /// Runs the step on `memory`, for which `r` records it, and gives the
    /// output `loss`, or 0 without one.
    ///
    /// # Safety
    ///
    /// Each of `inputs` has the bytes of that input of the program.
    pub unsafe fn run(
        &self,
        memory: &Memory,
        r: &Recorded,
        inputs: &[*const c_void],
        scalars: &[f32],
    ) -> Result<f32, String> {
        assert_eq!(inputs.len(), self.inputs.len());
        assert_eq!(scalars.len(), self.scalars.len());
        assert!(self.arena_bytes as u64 <= memory.bytes);
        let card = self.card;
        // The status, the inputs and the scalars.
        let status = [0u8; 8];
        let scalars: Vec<[u8; 4]> = scalars.iter().map(|v| v.to_ne_bytes()).collect();
        let mut all: Vec<(u64, &[u8])> = vec![(0, &status)];
        for (&(at, bytes), &from) in self.inputs.iter().zip(inputs) {
            // SAFETY: the caller vouches for the inputs.
            all.push((at, unsafe {
                std::slice::from_raw_parts(from.cast(), bytes)
            }));
        }
        all.extend(
            self.scalars
                .iter()
                .zip(&scalars)
                .map(|(&at, v)| (at, &v[..])),
        );
        let mut q = card.lock();
        let mut copies = Vec::new();
        let mut used = 0;
        for (mut at, mut from) in all {
            while !from.is_empty() {
                if used == ROOM {
                    memory.copies(&mut q, &copies, true)?;
                    copies.clear();
                    used = 0;
                }
                let (part, rest) = from.split_at(from.len().min(ROOM - used));
                let start = TABLES + used;
                card.shared_mut(&mut q, start, part.len())
                    .copy_from_slice(part);
                copies.push(region(start as u64, at, part.len()));
                used += part.len().next_multiple_of(4).min(ROOM - used);
                at += part.len() as u64;
                from = rest;
            }
        }
        let c = q.copies;
        card.recorded(c, true, || memory.record_copies(c, &copies, true))?;
        let commands: Vec<Object> = [c].iter().chain(&r.commands).copied().collect();
        card.run(&mut q, &commands)?;
        let result = card.shared_mut(&mut q, RESULT, 8);
        let word = |k: usize| u32::from_ne_bytes(result[k..k + 4].try_into().unwrap());
        match (word(0), self.loss) {
            (0, Some(_)) => Ok(f32::from_bits(word(4))),
            (0, None) => Ok(0.0),
            _ => Err("the step failed: a token index is out of range".into()),
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        for &p in &self.pipelines {
            // SAFETY: nothing runs, and commands borrow the program.
            unsafe { (self.card.f.destroy_pipeline)(self.card.device, p, null()) };
        }
        self.card
            .free_table((self.table, self.each * self.kernels.len()));
    }
}

/// The steps of a program on the graphics card with the clock of the card.
pub struct Timed {
    /// The name of the card and its driver's view of it.
    pub card: String,
    /// The milliseconds of each step without the clock in it, as the host sees
    /// them.
    pub steps: Vec<f64>,
    /// What each kernel does and its milliseconds in a step, the mean.
    pub kernels: Vec<(String, f64)>,
}

/// Runs `p` on the graphics card with numbers that are as good as any: `warm`
/// steps, then `steps` whose time counts and then `steps` with a look at the
/// clock of the card after each kernel. Its inputs are tokens below `tokens`.
pub fn time_vulkan(
    p: &KernelProgram,
    layout: &Layout,
    tokens: usize,
    warm: usize,
    steps: usize,
) -> Result<Timed, String> {
    let program = Program::new(p, layout, crate::native::jobs(), card()?.block)?;
    let card = program.card;
    let memory = Memory::new(program.arena_bytes)?;
    let mut rng = 1u64;
    let mut next = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng >> 33
    };
    // Bits that are small numbers in f32, in f16 and bf16 and as the codes and
    // scales of q8 and q4.
    for (&at, &b) in program.persistent.iter().zip(&p.persistent) {
        let bits = if p.buffer(b).dtype == DType::F16 {
            0x2400
        } else {
            0x3c00
        };
        let all: Vec<u8> = (0..p.buffer(b).bytes().div_ceil(2))
            .flat_map(|_| (bits | next() as u16 & 0x81ff).to_le_bytes())
            .collect();
        memory.upload(at, &all[..p.buffer(b).bytes() as usize])?;
    }
    let inputs: Vec<Vec<u32>> = (p.inputs.iter().map(|&b| p.buffer(b)))
        .map(|b| match b.dtype {
            DType::F32 => vec![1f32.to_bits(); b.elems],
            _ => (0..b.elems)
                .map(|_| (next() % tokens as u64) as u32)
                .collect(),
        })
        .collect();
    let inputs: Vec<*const c_void> = inputs.iter().map(|i| i.as_ptr().cast()).collect();
    let scalars = vec![1e-4f32; p.scalars.len()];
    // SAFETY: each input has the values of its type, of four bytes each.
    let run = |r: &Recorded| unsafe { program.run(&memory, r, &inputs, &scalars) };
    let plain = program.on(&memory)?;
    let mut times = Vec::new();
    for _ in 0..warm + steps {
        let start = std::time::Instant::now();
        run(&plain)?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let parts = parts(&program.kernels, card.groups as usize);
    let n = parts.iter().map(|p| p.len() + 1).sum::<usize>();
    let info = vk::QueryPoolCreateInfo {
        kind: 11,
        next: null(),
        flags: 0,
        query: 2,
        count: n as u32,
        statistics: 0,
    };
    let (f, device) = (&card.f, card.device);
    let mut pool = 0;
    // SAFETY: the device is alive and the pointers are to live locals.
    check("clock", unsafe {
        (f.create_stamps)(device, &info, null(), &mut pool)
    })?;
    let what = describe(p, layout);
    let mut kernels: Vec<_> = what.into_iter().map(|w| (w, 0.0)).collect();
    let mut watched = || {
        let r = program.record(&memory, &parts, pool)?;
        for _ in 0..steps {
            run(&r)?;
            let mut all = vec![0u64; n];
            // SAFETY: `all` has room for them, of 64 bits each, and the step
            // has ended.
            check("clock", unsafe {
                (f.stamps)(device, pool, 0, n as u32, n * 8, all.as_mut_ptr(), 8, 3)
            })?;
            let mut at = 0;
            for part in &parts {
                for p in part {
                    let ticks = all[at + 1].saturating_sub(all[at]);
                    kernels[p.kernel].1 += ticks as f64 * card.tick as f64 * 1e-6 / steps as f64;
                    at += 1;
                }
                at += 1;
            }
        }
        Ok(())
    };
    let done = watched();
    // SAFETY: nothing runs.
    unsafe { (f.destroy_stamps)(device, pool, null()) };
    done.map(|()| Timed {
        card: card.name.clone(),
        steps: times.split_off(warm),
        kernels,
    })
}

/// The commands of a program on one arena.
pub(crate) struct Recorded {
    card: &'static Card,
    commands: Vec<Object>,
}

impl Drop for Recorded {
    fn drop(&mut self) {
        if self.commands.is_empty() {
            return;
        }
        let q = self.card.lock();
        let (n, all) = (self.commands.len() as u32, self.commands.as_ptr());
        // SAFETY: the queue is locked and nothing runs.
        unsafe { (self.card.f.free_commands)(self.card.device, q.commands, n, all) };
    }
}

impl Card {
    /// The compiled kernel of the module `code`, whose entry point is `main`.
    fn pipeline(&self, code: &[u32]) -> Result<Handle, String> {
        let (f, device) = (&self.f, self.device);
        let info = vk::ShaderModuleCreateInfo {
            kind: 16,
            next: null(),
            flags: 0,
            bytes: size_of_val(code),
            code: code.as_ptr(),
        };
        // SAFETY: the device is alive, the pointers are to live locals and any
        // thread may make a pipeline.
        unsafe {
            let mut module = 0;
            check(
                "kernels",
                (f.create_module)(device, &info, null(), &mut module),
            )?;
            let info = vk::ComputePipelineCreateInfo {
                kind: 29,
                next: null(),
                // A dispatch may start at any group.
                flags: 0x10,
                stage: vk::StageCreateInfo {
                    kind: 18,
                    next: null(),
                    flags: 0,
                    stage: COMPUTE,
                    module,
                    name: c"main".as_ptr(),
                    specialization: null(),
                },
                layout: self.layout,
                base: 0,
                base_index: -1,
            };
            let mut pipeline = 0;
            let code = (f.create_pipelines)(device, 0, 1, &info, null(), &mut pipeline);
            (f.destroy_module)(device, module, null());
            check("kernels", code).map(|()| pipeline)
        }
    }
}

#[cfg(test)]
mod tests;
