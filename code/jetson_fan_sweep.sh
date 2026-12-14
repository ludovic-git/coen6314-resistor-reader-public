#!/bin/bash
# Fan sweep to locate a fan noise (guide, section 16). From ~/coen6314: sudo bash code/jetson_fan_sweep.sh
# Stops nvfancontrol, sets the fan to fixed speeds (20 s each), prints PWM, RPM and temperature,
# then restarts nvfancontrol whatever happens (end, Ctrl+C or error).
# Safety: run it idle (no training). Above 65 C the test stops and the fan goes to full speed.
PWM=/sys/devices/platform/pwm-fan/hwmon/hwmon0/pwm1
RPM=$(ls /sys/class/hwmon/hwmon*/rpm | head -1)
HOLD=20
LIMIT=65000

ZONE=/sys/class/thermal/thermal_zone8   # tj-thermal: its step_wise governor also sets the fan
OLD_POLICY=$(cat $ZONE/policy)

restore() {
    echo $OLD_POLICY > $ZONE/policy
    echo 255 > $PWM
    systemctl start nvfancontrol
    echo; echo "nvfancontrol restarted; the fan is back under automatic control."
}
trap restore EXIT

temp() { cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1; }

systemctl stop nvfancontrol
echo user_space > $ZONE/policy   # the kernel no longer changes the fan speed during the test
step=0
for pwm in 255 224 192 160 128 96 64 46 35 25 0; do
    step=$((step + 1))
    [ $pwm -eq 0 ] && hold=15 || hold=$HOLD
    echo $pwm > $PWM
    echo; echo "=== Step $step/11: PWM $pwm/255 for $hold s - listen now ==="
    for i in $(seq 1 $hold); do
        t=$(temp)
        printf "\r  set %3s  read %3s  RPM %5s  hottest %4.1f C  (%2s s)" $pwm $(cat $PWM) $(cat $RPM) $(echo "$t/1000" | bc -l) $i
        if [ "$t" -gt "$LIMIT" ]; then echo; echo "Above 65 C: stopping the test."; exit 1; fi
        sleep 1
    done
done
echo; echo "Sweep finished."
