use std::process::Command;

use anyhow::{Result, bail};
use serde::Serialize;

pub const MINIMUM_RAM_BYTES: u64 = 64 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HardwareProfile {
    pub chip: String,
    pub architecture: String,
    pub ram_bytes: u64,
    pub os_version: String,
    pub metal_supported: bool,
    pub metal_compiler_available: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CompatibilityCheck {
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Serialize)]
pub struct CompatibilityReport {
    pub compatible: bool,
    pub hardware: HardwareProfile,
    pub ram_gib: f64,
    pub minimum_ram_gib: u64,
    pub checks: Vec<CompatibilityCheck>,
    pub verification_scope: &'static str,
    pub recommendation: &'static str,
}

pub fn evaluate(profile: HardwareProfile) -> CompatibilityReport {
    let apple_silicon = matches!(profile.architecture.as_str(), "arm64" | "aarch64")
        && profile.chip.starts_with("Apple ");
    let enough_ram = profile.ram_bytes >= MINIMUM_RAM_BYTES;
    let os_detected =
        !profile.os_version.trim().is_empty() && !profile.os_version.starts_with("unavailable");
    let checks = vec![
        CompatibilityCheck {
            name: "apple_silicon",
            passed: apple_silicon,
            detail: format!(
                "chip={}, architecture={}",
                profile.chip, profile.architecture
            ),
        },
        CompatibilityCheck {
            name: "memory_at_least_64_gib",
            passed: enough_ram,
            detail: format!(
                "detected {:.2} GiB; required >=64 GiB",
                profile.ram_bytes as f64 / MINIMUM_RAM_BYTES as f64 * 64.0
            ),
        },
        CompatibilityCheck {
            name: "macos_detected",
            passed: os_detected,
            detail: profile.os_version.clone(),
        },
        CompatibilityCheck {
            name: "metal_runtime",
            passed: profile.metal_supported,
            detail: if profile.metal_supported {
                "system_profiler reports Metal support".to_owned()
            } else {
                "Metal runtime support was not detected".to_owned()
            },
        },
        CompatibilityCheck {
            name: "metal_compiler",
            passed: profile.metal_compiler_available,
            detail: if profile.metal_compiler_available {
                "xcrun found the Metal compiler; full Xcode is required for native builds"
                    .to_owned()
            } else {
                "xcrun could not find metal; select a full Xcode installation".to_owned()
            },
        },
    ];
    let compatible = checks.iter().all(|check| check.passed);
    CompatibilityReport {
        compatible,
        ram_gib: profile.ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        minimum_ram_gib: 64,
        hardware: profile,
        checks,
        verification_scope: "Only the current Apple M4 Pro/64 GB machine is physically verified; other 64+ GB Macs require runtime checks and performance calibration.",
        recommendation: "Run giga doctor, release tests, and giga bench on each target Mac. Compatibility does not guarantee the M4 Pro decode-performance target.",
    }
}

pub fn detect() -> CompatibilityReport {
    let chip = command_output("sysctl", &["-n", "machdep.cpu.brand_string"]);
    let architecture = command_output("uname", &["-m"]);
    let ram_bytes = command_output("sysctl", &["-n", "hw.memsize"])
        .parse::<u64>()
        .unwrap_or(0);
    let os_version = command_output("sw_vers", &["-productVersion"]);
    let graphics = Command::new("system_profiler")
        .arg("SPDisplaysDataType")
        .output();
    let metal_supported = graphics
        .as_ref()
        .is_ok_and(|output| output.status.success() && reports_metal(&output.stdout));
    let metal_compiler_available = Command::new("xcrun")
        .args(["--find", "metal"])
        .output()
        .is_ok_and(|output| output.status.success());
    evaluate(HardwareProfile {
        chip,
        architecture,
        ram_bytes,
        os_version: format_os_version(&os_version),
        metal_supported,
        metal_compiler_available,
    })
}

pub fn run() -> Result<()> {
    let report = detect();
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !report.compatible {
        bail!("this machine does not satisfy the documented compatibility requirements");
    }
    Ok(())
}

fn command_output(command: &str, args: &[&str]) -> String {
    match Command::new(command).args(args).output() {
        Ok(output) if output.status.success() => {
            String::from_utf8_lossy(&output.stdout).trim().to_owned()
        }
        Ok(output) => format!("unavailable ({} exited with {})", command, output.status),
        Err(error) => format!("unavailable ({command}: {error})"),
    }
}

fn format_os_version(version: &str) -> String {
    if version.starts_with("unavailable") {
        version.to_owned()
    } else {
        format!("macOS {version}")
    }
}

fn reports_metal(bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(bytes);
    text.lines().any(|line| {
        let line = line.trim().to_ascii_lowercase();
        (line.starts_with("metal support:") || line.starts_with("metal:"))
            && !line.contains("not supported")
            && !line.contains("unsupported")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(chip: &str, ram_bytes: u64) -> HardwareProfile {
        HardwareProfile {
            chip: chip.to_owned(),
            architecture: "arm64".to_owned(),
            ram_bytes,
            os_version: "macOS 15.0".to_owned(),
            metal_supported: true,
            metal_compiler_available: true,
        }
    }

    #[test]
    fn accepts_apple_silicon_families_at_or_above_64_gib() {
        for (chip, ram) in [
            ("Apple M1 Ultra", 64 * 1024 * 1024 * 1024),
            ("Apple M2 Ultra", 96 * 1024 * 1024 * 1024),
            ("Apple M3 Max", 128 * 1024 * 1024 * 1024),
            ("Apple M4 Pro", MINIMUM_RAM_BYTES),
            ("Apple M5 Max", 192 * 1024 * 1024 * 1024),
        ] {
            let report = evaluate(profile(chip, ram));
            assert!(report.compatible, "{chip} with {ram} bytes must pass");
        }
    }

    #[test]
    fn rejects_insufficient_memory_even_on_newer_chips() {
        for ram in [0, 32 * 1024 * 1024 * 1024, 64_000_000_000] {
            let report = evaluate(profile("Apple M5 Max", ram));
            assert!(!report.compatible);
            assert!(
                report
                    .checks
                    .iter()
                    .any(|check| check.name == "memory_at_least_64_gib" && !check.passed)
            );
        }
    }

    #[test]
    fn rejects_intel_missing_metal_and_missing_toolchain() {
        let mut intel = profile("Intel Core i9", MINIMUM_RAM_BYTES);
        intel.architecture = "x86_64".to_owned();
        assert!(!evaluate(intel).compatible);

        let mut no_runtime = profile("Apple M4 Pro", MINIMUM_RAM_BYTES);
        no_runtime.metal_supported = false;
        assert!(!evaluate(no_runtime).compatible);

        let mut no_compiler = profile("Apple M4 Pro", MINIMUM_RAM_BYTES);
        no_compiler.metal_compiler_available = false;
        assert!(!evaluate(no_compiler).compatible);
    }

    #[test]
    fn parses_metal_capability_without_a_chip_allowlist() {
        assert!(reports_metal(b"      Metal Support: Metal 3\n"));
        assert!(reports_metal(b"      Metal: Supported\n"));
        assert!(!reports_metal(b"      Metal Support: Not supported\n"));
        assert!(!reports_metal(b"      Chipset Model: Apple M4 Pro\n"));
    }
}
