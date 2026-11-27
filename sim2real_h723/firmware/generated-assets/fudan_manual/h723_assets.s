        AREA |.rodata.h723_assets|, DATA, READONLY, ALIGN=2
        EXPORT H723_SensorGeometryStart
        EXPORT H723_SensorGeometryEnd
        EXPORT H723_ManifestStart
        EXPORT H723_ManifestEnd
H723_SensorGeometryStart
        INCBIN ../../assets/sensor_geometry.bin
H723_SensorGeometryEnd
        ALIGN 4
H723_ManifestStart
        INCBIN ../generated-assets/fudan_manual/manifest.json
H723_ManifestEnd
        END
