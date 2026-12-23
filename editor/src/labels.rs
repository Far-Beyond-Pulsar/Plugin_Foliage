//! What the level editor calls this plugin's entries, in the current language (`locales/`).

pub fn wind_title() -> String {
    rust_i18n::t!("Foliage.Wind.Title").into_owned()
}

pub fn wind_sidebar_title() -> String {
    rust_i18n::t!("Foliage.Wind.SidebarTitle").into_owned()
}

pub fn wind_sidebar_missing() -> String {
    rust_i18n::t!("Foliage.Wind.SidebarMissing").into_owned()
}

pub fn wind_missing_note() -> String {
    rust_i18n::t!("Foliage.Wind.MissingNote").into_owned()
}

pub fn create_wind() -> String {
    rust_i18n::t!("Foliage.Wind.Create").into_owned()
}
