package com.scamanalyzer

import android.app.Application
import com.facebook.react.PackageList
import com.facebook.react.ReactApplication
import com.facebook.react.ReactNativeHost
import com.facebook.react.ReactPackage
import com.facebook.react.defaults.DefaultNewArchitectureEntryPoint
import com.facebook.react.defaults.DefaultReactNativeHost
import com.facebook.soloader.SoLoader
import com.voice.voice.VoicePackage // @react-native-voice/voice
import com.rnaudiorecord.AudioRecordPackage // react-native-audio-record (if packaged)
// WebSocket and permissions packages are registered via PackageList autolinking in RN 0.73+

class MainApplication : Application(), ReactApplication {

    override val reactNativeHost: ReactNativeHost = object : DefaultReactNativeHost(this) {
        override fun getUseDeveloperSupport(): Boolean = BuildConfig.DEBUG
        override fun getPackages(): List<ReactPackage> = PackageList(this).packages
    }

    override fun onCreate() {
        super.onCreate()
        SoLoader.init(this, false)
    }
}
