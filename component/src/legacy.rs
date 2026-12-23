//! Names retired classes had in saved levels. The plugin's root registers each as a
//! class rename (`pulsar_class::records::ClassRenameRegistration`), so a level that
//! names one loads it as its replacement and the next save writes the new name.
//!
//! Temporary: this module goes one release after the rename ships (phase V8 of
//! `.agents/FOLIAGE_VOLUME_PLAN.md`); a level not saved by then no longer reads.

/// The class of a stored foliage layer before it was [`crate::FoliageVolume`]. Its data
/// (`file`, `enabled`, `virtual_geometry`) is read unchanged.
pub const RETIRED_STORED_CLASS_NAME: &str = "StoredFoliageComponent";
