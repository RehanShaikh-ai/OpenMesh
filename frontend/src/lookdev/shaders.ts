export const ColorGradeVignetteShader = {
  name: "ColorGradeVignetteShader",
  uniforms: {
    tDiffuse: { value: null },
    uContrast: { value: 1.0 },
    uSaturation: { value: 1.0 },
    uWhiteBalanceTemp: { value: 0.0 },
    uWhiteBalanceTint: { value: 0.0 },
    uVignetteEnabled: { value: 0.0 },
    uVignetteIntensity: { value: 0.28 },
    uVignetteSmoothness: { value: 0.55 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uContrast;
    uniform float uSaturation;
    uniform float uWhiteBalanceTemp;
    uniform float uWhiteBalanceTint;
    uniform float uVignetteEnabled;
    uniform float uVignetteIntensity;
    uniform float uVignetteSmoothness;
    varying vec2 vUv;

    void main() {
      // Runs in linear HDR light space BEFORE OutputPass tone mapping & sRGB encoding
      vec4 texel = texture2D(tDiffuse, vUv);
      vec3 col = max(texel.rgb, vec3(0.0));

      // Linear white balance temperature (warm/cool) & tint (green/magenta)
      col.r *= max(0.2, 1.0 + uWhiteBalanceTemp * 0.24 + uWhiteBalanceTint * 0.08);
      col.g *= max(0.2, 1.0 + uWhiteBalanceTemp * 0.03 - uWhiteBalanceTint * 0.16);
      col.b *= max(0.2, 1.0 - uWhiteBalanceTemp * 0.24 + uWhiteBalanceTint * 0.08);

      // Contrast around perceptual mid-gray in linear space (~0.214) while preserving HDR headroom
      const float pivot = 0.214;
      col = max((col - pivot) * uContrast + pivot, vec3(0.0));

      // Accurate Rec.709 linear luminance saturation
      float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
      col = max(mix(vec3(luma), col, uSaturation), vec3(0.0));

      // Smooth radial vignette in linear light
      if (uVignetteEnabled > 0.5) {
        vec2 centered = vUv - 0.5;
        float dist = length(centered) * 1.41421356;
        float inner = clamp(0.85 - uVignetteSmoothness * 0.55, 0.15, 0.85);
        float vig = smoothstep(inner, 1.12, dist);
        col *= 1.0 - vig * clamp(uVignetteIntensity, 0.0, 0.92);
      }

      gl_FragColor = vec4(col, texel.a);
    }
  `,
};

export const SplitCompareShader = {
  name: "SplitCompareShader",
  uniforms: {
    tBefore: { value: null },
    tAfter: { value: null },
    uSplitX: { value: 0.5 },
    uResolutionX: { value: 1280.0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tBefore;
    uniform sampler2D tAfter;
    uniform float uSplitX;
    uniform float uResolutionX;
    varying vec2 vUv;

    void main() {
      vec4 beforeCol = texture2D(tBefore, vUv);
      vec4 afterCol = texture2D(tAfter, vUv);
      vec4 col = vUv.x < uSplitX ? beforeCol : afterCol;

      float pxDist = abs(vUv.x - uSplitX) * max(1.0, uResolutionX);
      if (pxDist < 1.25) {
        col.rgb = mix(col.rgb, vec3(0.93, 0.95, 1.0), 0.78);
      }
      gl_FragColor = col;
    }
  `,
};
